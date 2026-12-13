"""Spaceship Titanic - 5 dobras x 3 configs do TabPFN v3.5 FT.

Confirmacao do achado do sweep de 1 dobra (LICOES #92): `n_estimators=4` deu
+0.00173 sobre o base na dobra inteira e +0.00886 no subconjunto limpo, ganho
que CRESCE no corte tipo-TEST mas ficou abaixo do MDE de 0.00686 (n=1739).

Desenho: 5 dobras (cobre as 8693 linhas) x 3 configs = 15 fits.
Mais dobras, nao mais seeds: o que reduz o MDE de um teste PAREADO e' o numero
de linhas distintas de validacao, e a variancia relevante e' so a das linhas
onde os dois configs discordam (~2%). Projecao: MDE cai de 0.00686 para ~0.003.

Sobrepoe/estende o sweep anterior: os resultados vao em `fivefold_ft.json`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path("/kaggle/working")
WORK.mkdir(parents=True, exist_ok=True)
OUT = WORK
RESULT = OUT / "cvrepeat_ft.json"

# --- dependencias: tabpfn nao vem na imagem do Kaggle ---------------------
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--no-input",
     "tabpfn==10.3.0", "scikit-learn<1.10"],
    check=True,
)

# O wheel padrao do torch no PyPI e CPU-only. Com GPU habilitada o Kaggle ja
# traz um torch CUDA; se o pip o rebaixou, reinstala a build cu12x.
import shutil as _shutil

import torch  # noqa: E402

_GPU_PRESENT = _shutil.which("nvidia-smi") is not None
if _GPU_PRESENT and not torch.cuda.is_available():
    for _idx in ("https://download.pytorch.org/whl/cu124",
                 "https://download.pytorch.org/whl/cu121"):
        _r = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-input",
             "--force-reinstall", "torch", "--index-url", _idx],
        )
        if _r.returncode == 0 and torch.cuda.is_available():
            break

# --- token do Prior Labs: secret, nunca hardcoded -------------------------
# VERIFICADO: o Kaggle monta datasets em /kaggle/input/datasets/<owner>/<slug>/,
# NAO em /kaggle/input/<slug>/ (medido com o kernel spaceship-diag-mount v2).
for cand in [Path("/kaggle/input/datasets/fabiomorali/tabpfn-token-fabio/token.txt"),
             *sorted(Path("/kaggle/input").rglob("token.txt"))]:
    if cand.exists():
        os.environ["TABPFN_TOKEN"] = cand.read_text().strip()
os.environ["TABPFN_NO_BROWSER"] = "1"
HAS_TOKEN = bool(os.environ.get("TABPFN_TOKEN"))

# --- shim: tabpfn 10.3 importa is_pandas_df, removido no sklearn 1.10 -----
import types  # noqa: E402

import sklearn.utils  # noqa: E402

try:
    _skdf = sklearn.utils._dataframe
except AttributeError:
    _skdf = types.ModuleType("sklearn.utils._dataframe")
    sys.modules["sklearn.utils._dataframe"] = _skdf
    sklearn.utils._dataframe = _skdf
_shim = {
    "is_pandas_df": lambda X: isinstance(X, pd.DataFrame),
    "is_df_or_series": lambda X: isinstance(X, (pd.DataFrame, pd.Series, pd.Index)),
    "is_pandas_df_or_series": lambda X: isinstance(X, (pd.DataFrame, pd.Series, pd.Index)),
    "is_polars_df": lambda X: hasattr(X, "collect_schema"),
    "is_polars_df_or_series": lambda X: hasattr(X, "collect_schema"),
    "is_pyarrow_data": lambda X: hasattr(X, "to_pandas"),
}
for _name, _fn in _shim.items():
    if not hasattr(_skdf, _name):
        setattr(_skdf, _name, _fn)

from sklearn.model_selection import StratifiedKFold  # noqa: E402
from tabpfn.constants import ModelVersion  # noqa: E402
from tabpfn.errors import TabPFNCUDAOutOfMemoryError  # noqa: E402
from tabpfn.finetuning import FinetunedTabPFNClassifier  # noqa: E402

# --- features.py embutido: o Kaggle so copia o code_file, nao os vizinhos ---
_FEATURES_SRC = r"""'''Feature engineering unico, aplicado igual em train e test.

Toda feature nova entra por GRUPO nomeado, para que a ablation (reports/ablation.csv)
possa ligar/desligar um grupo e medir o delta em CV.

Regras respeitadas (docs/DOSSIE-COMPETICAO.md):
- as 5 colunas de gasto originais permanecem, alem dos agregados (regra 4);
- deck nao vira ordinal: fica categorico (regra 5);
- nenhum outlier e removido e nenhum NaN e imputado por mediana global
  sem medicao (regra 6) — a imputacao por grupo e um grupo opcional medido.
'''

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SPEND = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
CATEGORICAL = ["HomePlanet", "Destination", "Deck", "Side", "Sector", "Sector200"]

# Ordem canonica dos grupos. O baseline documentado (0.80962) e:
#   BASE + SPEND_LOG + TOTAL + CABIN_NUM + CABIN_COUNT + POS
FEATURE_GROUPS = [
    "BASE",          # HomePlanet, CryoSleep, Deck, Destination, Age, VIP, Side
    "SPEND_LOG",     # log1p das 5 colunas originais de gasto
    "TOTAL",         # TotalSpend (log1p)
    "SPEND_SPLIT",   # Service (RoomService+Spa+VRDeck) x Consumption (FoodCourt+ShoppingMall)
    "NO_SPEND",      # indicador de gasto total zero
    "CABIN_NUM",     # numero da cabine
    "CABIN_COUNT",   # quantas pessoas na mesma cabine
    "CABIN_REGION",  # bloco de 300 do numero da cabine
    "GROUP_SIZE",    # tamanho do grupo de viagem
    "SOLO",          # viaja sozinho
    "POS",           # posicao dentro do grupo (gggg_pp)
    "IMPUTE_GROUP",  # HomePlanet/Destination/CryoSleep/VIP por grupo
    "DECK_SAFE",     # indicador binario de deck seguro
    "SURNAME",       # tamanho de familia pelo sobrenome
    "MISSING_FLAGS", # flags de ausencia por coluna critica
    # --- grupos espaciais (medidos: taxa do alvo varia por faixa de cabine) ---
    "SECTOR",        # (Deck, CNum//100) como categoria — a celula fisica da nave
    "SECTOR_200",    # (Deck, CNum//200) — versao mais grosseira, menos celulas
    "DECK_PCT",      # posicao relativa da cabine dentro do deck (0..1)
    "ANOM_BAND",     # faixa 800..1200 do deck G (taxa 0.63-0.75 vs 0.42 no resto)
    # --- grupos relativos ao proprio grupo (ver src/exp_group_rel.py) ---
    "GRP_SPEND_SHARE",  # gasto pessoal / gasto do grupo
    "GRP_AGE",          # desvio da idade contra a mediana do grupo + e a crianca?
    "CABIN_OCC",        # ocupacao da cabine (distinta de GroupSize)
    "CABIN_SPREAD",     # quantas cabines distintas o grupo ocupa (cisao familia-cabina)
    "AGE_GROUP",        # idade imputada pela mediana do grupo + flag "era ausente"
]

BASELINE_GROUPS = [
    "BASE", "SPEND_LOG", "TOTAL", "CABIN_NUM", "CABIN_COUNT", "POS",
]


@dataclass
class FeatureSet:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y: np.ndarray
    groups: list[str] = field(default_factory=list)

    @property
    def columns(self) -> list[str]:
        return list(self.X_train.columns)


def _split_ids(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    parts = d.PassengerId.str.split("_", expand=True)
    d["Group"] = parts[0].astype(int)
    d["Pos"] = parts[1].astype(int)
    return d


def _split_cabin(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    cab = d.Cabin.str.split("/", expand=True)
    d["Deck"] = cab[0]
    d["CabNum"] = pd.to_numeric(cab[1], errors="coerce")
    d["Side"] = cab[2]
    return d


def build_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    groups: list[str] | None = None,
) -> FeatureSet:
    '''Constroi features para train e test numa passada.

    `groups` seleciona quais grupos entram. Default = BASELINE_GROUPS.
    '''
    active = list(BASELINE_GROUPS if groups is None else groups)
    unknown = set(active) - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"grupos desconhecidos: {sorted(unknown)}")

    y = train.Transported.astype(int).to_numpy()
    n_train = len(train)
    combined = pd.concat(
        [train.drop(columns=["Transported"]), test], ignore_index=True
    )
    d = _split_ids(combined)
    d = _split_cabin(d)

    # Tudo que depende de agregacao usa apenas o proprio dado (groupby), nunca o alvo.
    counts = d.Group.map(d.Group.value_counts())
    d["GroupSize"] = counts
    d["Solo"] = (counts == 1).astype(int)
    if "CABIN_COUNT" in active:
        d["CabinCount"] = d.groupby("Cabin").PassengerId.transform("count")
    if "CABIN_REGION" in active:
        d["CabinRegion"] = (d.CabNum // 300).astype("float")
        d.loc[d.CabNum.isna(), "CabinRegion"] = np.nan

    total = d[SPEND].sum(axis=1, min_count=1)
    d["TotalSpend"] = np.log1p(total)
    d["NoSpend"] = (total == 0).astype(float)
    d.loc[total.isna(), "NoSpend"] = np.nan
    for c in SPEND:
        d[f"log_{c}"] = np.log1p(d[c])
    service = d[["RoomService", "Spa", "VRDeck"]].sum(axis=1, min_count=1)
    consumption = d[["FoodCourt", "ShoppingMall"]].sum(axis=1, min_count=1)
    d["log_Service"] = np.log1p(service)
    d["log_Consumption"] = np.log1p(consumption)

    if "SECTOR" in active:
        # Celula fisica da nave: deck + centena do numero da cabine.
        # Medido: taxa do alvo oscila de 0.30 (F/300) a 0.75 (G/900).
        sector = d.Deck.astype("string") + "_" + (d.CabNum // 100).astype("Int64").astype("string")
        d["Sector"] = sector.astype(object).where(d.Deck.notna() & d.CabNum.notna(), np.nan).astype("category")
    if "SECTOR_200" in active:
        sector2 = d.Deck.astype("string") + "_" + (d.CabNum // 200).astype("Int64").astype("string")
        d["Sector200"] = sector2.astype(object).where(d.Deck.notna() & d.CabNum.notna(), np.nan).astype("category")
    if "DECK_PCT" in active:
        # Posicao relativa da cabine no seu deck: remove a escala absoluta do
        # numero e deixa o modelo ver "perto da proa/do meio/da popa".
        def _pct(s: pd.Series) -> pd.Series:
            lo, hi = s.min(), s.max()
            if pd.isna(lo) or pd.isna(hi) or hi == lo:
                return s * np.nan
            return (s - lo) / (hi - lo)
        d["DeckPct"] = d.groupby("Deck")["CabNum"].transform(_pct)
    if "ANOM_BAND" in active:
        # Faixa contigua do deck G com taxa muito acima do resto (0.63-0.75 vs 0.42).
        d["AnomBand"] = ((d.Deck == "G") & d.CabNum.between(800, 1200)).astype(float)
        d.loc[d.Deck.isna() | d.CabNum.isna(), "AnomBand"] = np.nan

    if "GRP_SPEND_SHARE" in active:
        # Gasto pessoal sobre o gasto do grupo, e gasto per capita do grupo.
        # Captura o "dependente com gasto zero cuja familia gasta" — sinal que
        # GroupSize/Solo nao veem.
        grp_total = d.groupby("Group")[SPEND].transform("sum").sum(axis=1, min_count=1)
        d["SpendShare"] = (d[SPEND].sum(axis=1, min_count=1) / (grp_total + 1)).fillna(0)
        d["GrpSpendPC"] = np.log1p(grp_total / d["GroupSize"].replace(0, np.nan))

    if "GRP_AGE" in active:
        # Idade relativa ao grupo: crianca entre adultos e multigeracional.
        med = d.groupby("Group")["Age"].transform("median")
        d["AgeVsGroup"] = d["Age"] - med
        d["IsGroupChild"] = (d["Age"] < med - 10).astype(float)
        d.loc[d["Age"].isna() | med.isna(), "IsGroupChild"] = np.nan
        spread = d.groupby("Group")["Age"].transform(lambda s: s.max() - s.min())
        d["GrpAgeSpread"] = spread

    if "CABIN_OCC" in active:
        # Ocupacao da cabine. Distinta de GroupSize: um grupo pode ocupar
        # varias cabines e uma cabine pode misturar grupos.
        occ = d.groupby("Cabin").PassengerId.transform("count")
        d["CabinOcc"] = occ.where(d.Cabin.notna(), np.nan)

    if "CABIN_SPREAD" in active:
        # Cisao familia-cabina: quantas cabines DISTINTAS o grupo ocupa.
        # Medida no dado: a fracao de cabines ocupadas cai de 1.0 (solo)
        # para 0.17-0.25 em grupos de 5-8 — a coerencia intra-grupo so
        # vale quando o grupo compartilha espaco fisico; com a familia
        # espalhada em cabines/lados, o sinal de bloco quebra.
        spread = d.groupby("Group")["Cabin"].transform(
            lambda s: s.dropna().nunique()
        )
        d["CabinSpread"] = spread.astype(float)
        d["CabinSpreadFrac"] = (spread / d["GroupSize"].replace(0, np.nan)).astype(float)

    if "AGE_GROUP" in active:
        # Idade imputada pela mediana do grupo. Medido no dado: 270 NaN de Age
        # (2.08%), dos quais 126 (46.7%) tem alguem com idade no grupo; o erro
        # |Age - mediana(grupo)| nos conhecidos e 0.00 na mediana e 4.50 no p75.
        # A ausencia e MNAR e agrupada (familia viaja junto), entao a mediana
        # global apaga sinal. Flag preserva o "era ausente" para o modelo.
        med = pd.Series(
            np.asarray(d.groupby("Group")["Age"].transform("median"), dtype=float),
            index=d.index,
        )
        d["AgeWasMissing"] = d["Age"].isna().astype(float)
        d["AgeGroupMedian"] = d["Age"].fillna(med)

    if "IMPUTE_GROUP" in active:
        for col in ["HomePlanet", "Destination", "CryoSleep", "VIP"]:
            mode = d.groupby("Group")[col].transform(
                lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan
            )
            d[col] = d[col].fillna(mode)

    if "DECK_SAFE" in active:
        # Decks com taxa acima da media (B, C, G, A) = "seguros".
        d["DeckSafe"] = d.Deck.isin(["A", "B", "C", "G"]).astype(float)
        d.loc[d.Deck.isna(), "DeckSafe"] = np.nan

    if "SURNAME" in active:
        surname = d.Name.str.split().str[-1]
        fam = surname.map(surname.value_counts())
        fam = fam.where(fam <= 100)
        d["FamilySize"] = fam

    cols: list[str] = []
    if "BASE" in active:
        cols += ["HomePlanet", "CryoSleep", "Deck", "Destination", "Age", "VIP", "Side"]
    if "SPEND_LOG" in active:
        cols += [f"log_{c}" for c in SPEND]
    if "TOTAL" in active:
        cols += ["TotalSpend"]
    if "SPEND_SPLIT" in active:
        cols += ["log_Service", "log_Consumption"]
    if "NO_SPEND" in active:
        cols += ["NoSpend"]
    if "CABIN_NUM" in active:
        cols += ["CabNum"]
    if "CABIN_COUNT" in active:
        cols += ["CabinCount"]
    if "CABIN_REGION" in active:
        cols += ["CabinRegion"]
    if "GROUP_SIZE" in active:
        cols += ["GroupSize"]
    if "SOLO" in active:
        cols += ["Solo"]
    if "POS" in active:
        cols += ["Pos"]
    if "DECK_SAFE" in active:
        cols += ["DeckSafe"]
    if "SECTOR" in active:
        cols += ["Sector"]
    if "SECTOR_200" in active:
        cols += ["Sector200"]
    if "DECK_PCT" in active:
        cols += ["DeckPct"]
    if "ANOM_BAND" in active:
        cols += ["AnomBand"]
    if "GRP_SPEND_SHARE" in active:
        cols += ["SpendShare", "GrpSpendPC"]
    if "GRP_AGE" in active:
        cols += ["AgeVsGroup", "IsGroupChild", "GrpAgeSpread"]
    if "CABIN_OCC" in active:
        cols += ["CabinOcc"]
    if "CABIN_SPREAD" in active:
        cols += ["CabinSpread", "CabinSpreadFrac"]
    if "AGE_GROUP" in active:
        cols += ["AgeGroupMedian", "AgeWasMissing"]
    if "SURNAME" in active:
        cols += ["FamilySize"]
    if "MISSING_FLAGS" in active:
        for c in ["Cabin", "HomePlanet", "Age", "CryoSleep"]:
            d[f"isna_{c}"] = d[f"{'Cab' if c == 'Cabin' else c}"].isna().astype(float) \
                if c != "Cabin" else d["Deck"].isna().astype(float)
            cols.append(f"isna_{c}")

    assert cols, "nenhuma feature selecionada"

    # Coerencia de tipo nas colunas categoricas usadas pelo LightGBM.
    for c in CATEGORICAL:
        if c in cols:
            d[c] = d[c].astype("category")
    for c in ["CryoSleep", "VIP"]:
        if c in cols:
            d[c] = d[c].astype("float")

    X = d[cols]
    return FeatureSet(
        X_train=X.iloc[:n_train].reset_index(drop=True),
        X_test=X.iloc[n_train:].reset_index(drop=True),
        y=y,
        groups=active,
    )
"""
_ns: dict = {"__name__": "features"}
# @dataclass resolve cls.__module__ via sys.modules — registrar antes do exec
sys.modules["features"] = types.ModuleType("features")
exec(compile(_FEATURES_SRC, "features.py", "exec"), _ns)
BASELINE_GROUPS = _ns["BASELINE_GROUPS"]
build_features = _ns["build_features"]

SEED = 42
N_REPEATS = 2          # 2 x 5 = 10 dobras: divide a variancia de split pela metade
CTX_CHAIN = (50_000, 16_384, 8_192, 4_096)
PRED_BATCH = 100  # o proprio erro de OOM do tabpfn nomeia esta causa

BASE = dict(epochs=30, learning_rate=1e-5, early_stopping=True,
            early_stopping_patience=8, validation_split_ratio=0.2)

# Ordem: primeiro o que o proprio run sinalizou (n_estimators), depois
# capacidade (epochs), depois passo/regularizacao.
# 1 config x 2 reps x 5 dobras = 10 fits (~1.7h no T4). Medido: 10 min/fit.
# Objetivo NAO e' comparar configs (ja' feito) e sim reduzir a variancia de
# split para que o delta base-vs-n4 caia abaixo do piso de ruido; sem isso
# nenhum ganho de ~0.003 e' distinguivel de zero (LICOES #122/#124).
CONFIGS: dict[str, dict] = {
    "n_est_all_4": {"n_estimators_finetune": 4, "n_estimators_validation": 4,
                    "n_estimators_final_inference": 4},
}

OOM = (torch.cuda.OutOfMemoryError, TabPFNCUDAOutOfMemoryError)


def log(m: str) -> None:
    print(m, flush=True)


def find_data() -> Path:
    for c in (Path("/kaggle/input/spaceship-titanic"),
              Path("/kaggle/input/titanic"), WORK / "data"):
        if (c / "train.csv").exists():
            return c
    for p in Path("/kaggle/input").rglob("train.csv"):
        if (p.parent / "test.csv").exists():
            return p.parent
    raise FileNotFoundError("train.csv nao encontrado")


def prep(fs):
    Xtr, Xte = fs.X_train.copy(), fs.X_test.copy()
    cat_idx: list[int] = []
    for j, col in enumerate(Xtr.columns):
        if str(Xtr[col].dtype) == "category" or Xtr[col].dtype == object:
            cats = pd.Index(sorted(set(Xtr[col].dropna().astype(str))
                                   | set(Xte[col].dropna().astype(str))))
            mp = {c: i for i, c in enumerate(cats)}
            Xtr[col] = Xtr[col].astype(str).map(mp)
            Xte[col] = Xte[col].astype(str).map(mp)
            cat_idx.append(j)
        else:
            Xtr[col] = pd.to_numeric(Xtr[col], errors="coerce")
            Xte[col] = pd.to_numeric(Xte[col], errors="coerce")
    return Xtr, Xte, cat_idx


def fit_config(name: str, over: dict, Xtr, y, cat_idx, tri, vai, fold: int) -> dict:
    import gc

    kwargs = {**BASE, **over}
    last = None
    for ctx in CTX_CHAIN:
        try:
            m = FinetunedTabPFNClassifier(
                device="cuda", model_version=ModelVersion.V3_5,
                extra_classifier_kwargs={"categorical_features_indices": cat_idx},
                random_state=SEED, use_activation_checkpointing=True,
                n_finetune_ctx_plus_query_samples=ctx, **kwargs)
            m.fit(Xtr.iloc[tri], y[tri])
            p = np.concatenate([
                m.predict_proba(Xtr.iloc[vai][i:i + PRED_BATCH])[:, 1]
                for i in range(0, len(vai), PRED_BATCH)])
            acc = float(((p >= 0.5) == y[vai]).mean())
            np.save(OUT / f"prob_{name}_f{fold}.npy", p)
            np.save(OUT / f"idx_f{fold}.npy", np.asarray(vai))
            rec = {"config": name, "fold": fold, "overrides": over, "ctx": ctx,
                   "n_val": int(len(vai)), "acc": round(acc, 5), "ok": True}
            del m
            gc.collect()
            torch.cuda.empty_cache()
            return rec
        except OOM as exc:
            last = f"OOM ctx={ctx}: {type(exc).__name__}"
            log(f"  [oom] {name} fold={fold} ctx={ctx}, reduzindo")
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            gc.collect()
            torch.cuda.empty_cache()
            return {"config": name, "fold": fold, "overrides": over, "ok": False,
                    "error": f"{type(exc).__name__}: {exc}"[:300]}
    return {"config": name, "fold": fold, "overrides": over, "ok": False,
            "error": last or "nenhum ctx coube"}


def main() -> int:
    if not HAS_TOKEN:
        RESULT.write_text(json.dumps({"error": "no_token"}, indent=2))
        log("SEM TOKEN: abortando")
        return 2

    d = find_data()
    train = pd.read_csv(d / "train.csv")
    test = pd.read_csv(d / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    Xtr, Xte, cat_idx = prep(fs)
    y = np.asarray(fs.y).astype(int).ravel()
    log(f"X {Xtr.shape} | cat {len(cat_idx)} | pos {y.mean():.4f} | gpu {torch.cuda.get_device_name(0)}")

    # chaves para o corte "limpo": no test nao existe irmao de grupo/cabine,
    # entao medir tambem nas linhas sem irmao no treino do fold (LICOES #88).
    grp = train["PassengerId"].astype(str).str.split("_").str[0].values
    cab = train["Cabin"].fillna("NA").values

    folds = []
    for rep in range(N_REPEATS):
        rs = SEED + 1000 * rep
        folds += list(StratifiedKFold(5, shuffle=True, random_state=rs)
                      .split(np.zeros(len(y)), y))
    log(f"{len(folds)} dobras ({N_REPEATS} reps x 5) x {len(CONFIGS)} configs "
        f"= {len(folds) * len(CONFIGS)} fits")

    results: list[dict] = []
    if RESULT.exists():
        try:
            results = json.loads(RESULT.read_text()).get("results", [])
        except json.JSONDecodeError:
            results = []
    done = {(r["config"], r["fold"]) for r in results if r.get("ok")}

    for fold, (tri, vai) in enumerate(folds):
        setg, setc = set(grp[tri]), set(cab[tri])
        clean = (~pd.Series(grp[vai]).isin(setg).values
                 & ~pd.Series(cab[vai]).isin(setc).values)
        log(f"[fold {fold}] treino {len(tri)} | val {len(vai)} | limpo {int(clean.sum())}")
        for name, over in CONFIGS.items():
            if (name, fold) in done:
                log(f"  [skip] {name} f{fold}")
                continue
            log(f"  [fit] {name} f{fold} {over or '(base)'} ...")
            rec = fit_config(name, over, Xtr, y, cat_idx, tri, vai, fold)
            results.append(rec)
            RESULT.write_text(json.dumps(
                {"design": {"folds": len(folds), "repeats": N_REPEATS, "seed": SEED,
                            "ctx_chain": list(CTX_CHAIN),
                            "configs": list(CONFIGS), "base": BASE,
                            "note": "CV repetida: 2x5=10 dobras reduz a variancia "
                                    "de split; MDE cai ~1/sqrt(2)"},
                 "results": results}, indent=2) + "\n")
            log(f"  [{'ok ' if rec['ok'] else 'ERR'}] {name} f{fold}: "
                f"{rec.get('acc', rec.get('error'))}")

    # ---- agregacao: acc media por config + delta pareado entre configs ----
    ok = [r for r in results if r.get("ok")]
    if not ok:
        log("nenhum config completou")
        return 1
    log("\n=== acc media nas 5 dobras ===")
    by = {}
    for r in ok:
        by.setdefault(r["config"], []).append(r["acc"])
    for name in CONFIGS:
        v = by.get(name, [])
        if v:
            log(f"  {name:14s} n={len(v)} media={np.mean(v):.5f} dp={np.std(v, ddof=1):.5f}")

    # pareado por linha, unindo as dobras (usa as probs salvas)
    log("\n=== delta PAREADO por linha (uniao das dobras) ===")
    def gather(name):
        ps, ys = [], []
        for fold in range(N_REPEATS * 5):
            pf, pf_i = OUT / f"prob_{name}_f{fold}.npy", OUT / f"idx_f{fold}.npy"
            if pf.exists() and pf_i.exists():
                ps.append(np.load(pf))
                ys.append(y[np.load(pf_i)])
        return (np.concatenate(ps), np.concatenate(ys)) if ps else (None, None)

    G = {n: gather(n) for n in CONFIGS}
    ref = "base"
    if G[ref][0] is not None:
        for name in CONFIGS:
            if name == ref or G[name][0] is None:
                continue
            a, ya = G[name]
            b, yb = G[ref]
            if len(a) != len(b) or not np.array_equal(ya, yb):
                log(f"  {name}: linhas nao alinham com {ref}, pulando")
                continue
            sa, sb = (a >= 0.5).astype(int), (b >= 0.5).astype(int)
            da, db = (sa == ya).astype(float), (sb == yb).astype(float)
            diff = da - db
            n = len(ya)
            se = diff.std(ddof=1) / np.sqrt(n)
            log(f"  {name:14s} vs {ref:14s}: n={n} discordam={int((sa != sb).sum())} "
                f"delta={diff.mean():+.5f} MDE={1.96 * se:.5f} "
                f"sig={'SIM' if abs(diff.mean()) > 1.96 * se else 'nao'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        RESULT.write_text(json.dumps({"error": "exception",
                                      "trace": traceback.format_exc()[-2000:]}, indent=2))
        sys.exit(1)
