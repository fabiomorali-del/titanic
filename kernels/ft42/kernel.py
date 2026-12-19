"""Spaceship Titanic - TabPFN v3.5 fine-tuned: 42 features vs 17, folds group-disjoint.

POR QUE ESTE KERNEL (medido em 2026-12-19):

1. O artefato publico (stack4, OOF 0.831128 / LB 0.82604) usa BASELINE_GROUPS = 17
   features. Ele NAO tem SECTOR, SECTOR_200, ANOM_BAND, DECK_PCT, CABIN_REGION.
2. Deck G e' 28.6% do TESTE (1222 de 4277 linhas) e o artefato acerta so' 0.726
   la', contra 0.875 fora. Deck G x Side P projeta 185 dos ~723 erros de teste
   em 609 linhas. ANOM_BAND (faixa 800..1200 do deck G, taxa 0.63-0.75) foi
   construida exatamente para essa regiao e o artefato nao a ve.
3. O FT anterior (kernels/tabpfn-ft) morreu no fold 3 por DISCO CHEIO, nao por
   GPU: gravava um checkpoint de 2.38 GB por fold e estourou o /kaggle/working.
   Aqui: output_dir=None (sem checkpoint) e resultado parcial gravado a CADA fold.

Desenho: 3 configs x 2 seeds x 5 folds, folds GROUP-DISJOINT (grupos de
PassengerId), para nao repetir o vazamento de 12 linhas que o StratifiedKFold em
linhas introduz (medido: 0.814103 vs 0.812723).

Saidas em /kaggle/working:
  - ft42_results.jsonl   (uma linha por fold, gravada na hora)
  - oof_<config>_s<seed>.npy
  - submission.csv       (melhor config, refit em todo o train)
  - ft42_summary.json
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path("/kaggle/working")
WORK.mkdir(parents=True, exist_ok=True)
RESULTS = WORK / "ft42_results.jsonl"


def log(*a):
    print(*a, flush=True)


# --- dependencias ---------------------------------------------------------
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--no-input",
     "tabpfn==10.3.0", "catboost", "scikit-learn<1.10"],
    check=True,
)

# O wheel do PyPI e' CPU-only; com GPU o Kaggle traz torch CUDA. Se o pip
# rebaixou, reinstala a build cu12x.
import shutil as _shutil  # noqa: E402

import torch  # noqa: E402

if _shutil.which("nvidia-smi") and not torch.cuda.is_available():
    for _idx in ("https://download.pytorch.org/whl/cu124",
                 "https://download.pytorch.org/whl/cu121"):
        _r = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-input",
             "--force-reinstall", "torch", "--index-url", _idx],
        )
        if _r.returncode == 0:
            import importlib

            importlib.reload(torch)
            if torch.cuda.is_available():
                break

# --- token do Prior Labs (dataset privado, nunca no codigo) ---------------
_tok = None
for root, _dirs, files in os.walk("/kaggle/input"):
    for fn in files:
        if not fn.endswith(".txt"):
            continue
        fp = Path(root) / fn
        try:
            txt = fp.read_text().strip()
        except Exception:
            continue
        if len(txt) > 20 and _tok is None:
            _tok = txt
            log(f"token lido de {fp} ({len(txt)} bytes)")
if _tok:
    os.environ["TABPFN_TOKEN"] = _tok
os.environ["TABPFN_NO_BROWSER"] = "1"
HAS_TOKEN = bool(os.environ.get("TABPFN_TOKEN"))

# --- tabpfn 10.3 importa is_pandas_df, removido no sklearn 1.10 ----------
import types  # noqa: E402

import sklearn.utils  # noqa: E402

try:
    import sklearn.utils._dataframe as _skdf
except ModuleNotFoundError:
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

from sklearn.metrics import accuracy_score  # noqa: E402

# ---------------------------------------------------------------------------
# src/features.py INLINE (byte-a-byte). O dataset privado
# fabiomorali/spaceship-features-module nao montou no kernel (ModuleNotFoundError
# em /kaggle/input), entao a fonte viaja no proprio script. Fonte unica continua
# sendo src/features.py; kernels/ft42/build.py regenera este bloco.
# ---------------------------------------------------------------------------
"""Feature engineering unico, aplicado igual em train e test.

Toda feature nova entra por GRUPO nomeado, para que a ablation (reports/ablation.csv)
possa ligar/desligar um grupo e medir o delta em CV.

Regras respeitadas (docs/DOSSIE-COMPETICAO.md):
- as 5 colunas de gasto originais permanecem, alem dos agregados (regra 4);
- deck nao vira ordinal: fica categorico (regra 5);
- nenhum outlier e removido e nenhum NaN e imputado por mediana global
  sem medicao (regra 6) — a imputacao por grupo e um grupo opcional medido.
"""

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
    """Constroi features para train e test numa passada.

    `groups` seleciona quais grupos entram. Default = BASELINE_GROUPS.
    """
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


SEEDS = [42, 7]
N_SPLITS = 5

# epochs=30 / lr=1e-5 = default do FinetunedTabPFNClassifier (o mesmo do FT
# que produziu o artefato). "long" dobra as epocas e triplica o lr.
FT_DEFAULT = dict(epochs=30, learning_rate=1e-5, early_stopping=True,
                  early_stopping_patience=8, validation_split_ratio=0.2,
                  n_finetune_ctx_plus_query_samples=50_000)
FT_LONG = dict(FT_DEFAULT, epochs=60, learning_rate=3e-5,
               early_stopping_patience=12)

CONFIGS = {
    # nome: (grupos de features, override do FT)
    "A17": (BASELINE_GROUPS, {}),
    "B42": (FEATURE_GROUPS, {}),
    "C42long": (FEATURE_GROUPS, FT_LONG),
}


def prep(fs):
    """Codifica categorias como inteiros; devolve indices categoricos."""
    Xtr, Xte = fs.X_train.copy(), fs.X_test.copy()
    cat_idx = []
    for j, col in enumerate(Xtr.columns):
        if str(Xtr[col].dtype) == "category" or Xtr[col].dtype == object:
            cats = pd.Index(sorted(set(Xtr[col].dropna().astype(str))
                                   | set(Xte[col].dropna().astype(str))))
            mapping = {c: i for i, c in enumerate(cats)}
            Xtr[col] = Xtr[col].astype(str).map(mapping)
            Xte[col] = Xte[col].astype(str).map(mapping)
            cat_idx.append(j)
        else:
            Xtr[col] = pd.to_numeric(Xtr[col], errors="coerce")
            Xte[col] = pd.to_numeric(Xte[col], errors="coerce")
    return Xtr, Xte, cat_idx


def group_folds(train, y, seed, n_splits=N_SPLITS):
    """Folds GROUP-DISJOINT, estratificados pela taxa do grupo.

    Ordena os grupos pela taxa do alvo e distribui em round-robin pelos folds;
    o jitter com seed so' desempata grupos de taxa identica (nao muda a
    estratificacao). Nenhum grupo aparece em treino e validacao ao mesmo tempo.
    """
    grp = train.PassengerId.str.split("_").str[0].astype(int).to_numpy()
    ug, inv = np.unique(grp, return_inverse=True)
    rate = np.array([y[grp == g].mean() for g in ug])
    rng = np.random.default_rng(seed)
    order = np.argsort(rate + rng.normal(0, 1e-6, len(rate)), kind="stable")
    fg = np.empty(len(ug), dtype=int)
    fg[order] = np.arange(len(ug)) % n_splits
    fold = fg[inv]
    return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(n_splits)], grp


def append(rec):
    with RESULTS.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def main():
    # O mount da competicao existe mas fica em /kaggle/input/competitions/<slug>
    # (medido em 2026-12-19; o caminho /kaggle/input/spaceship-titanic NAO existe).
    # NUNCA redistribuir os CSVs da competicao num dataset (Regra 7.B: proibe
    # transmitir/duplicar/publicar os Competition Data).
    cands = [Path("/kaggle/input/competitions/spaceship-titanic"),
             Path("/kaggle/input/spaceship-titanic")]
    base = next((c for c in cands if (c / "train.csv").exists()), None)
    if base is None:
        raise SystemExit("train.csv nao encontrado em nenhum mount")
    log(f"dados de {base}")
    train = pd.read_csv(base / "train.csv")
    test = pd.read_csv(base / "test.csv")
    y = train.Transported.astype(int).to_numpy()
    deck = train.Cabin.str.split("/").str[0].fillna("NA").to_numpy()
    is_g = deck == "G"
    test_deck = test.Cabin.str.split("/").str[0].fillna("NA")

    log(f"train {len(train)} | test {len(test)} | deck G no train {is_g.sum()} "
        f"({100*is_g.mean():.1f}%) | deck G no teste {(test_deck=='G').sum()} "
        f"({100*(test_deck=='G').mean():.1f}%)")
    log(f"cuda: {torch.cuda.is_available()} | token: {HAS_TOKEN}")
    if not (HAS_TOKEN and torch.cuda.is_available()):
        raise SystemExit("sem token ou sem GPU: este kernel exige os dois")

    from tabpfn.constants import ModelVersion
    from tabpfn.errors import TabPFNCUDAOutOfMemoryError
    from tabpfn.finetuning import FinetunedTabPFNClassifier

    # TabPFNCUDAOutOfMemoryError NAO herda de torch.cuda.OutOfMemoryError.
    OOM_ERRORS = (torch.cuda.OutOfMemoryError, TabPFNCUDAOutOfMemoryError)

    def fit_fold(X, Xte, cat_idx, tri, vai, seed, ftcfg):
        """Treina no fold e devolve (prob_val, prob_test). Sem checkpoint."""
        import gc

        last = None
        for ctx in (50_000, 16_384, 8_192, 4_096):
            try:
                m = FinetunedTabPFNClassifier(
                    device="cuda",
                    model_version=ModelVersion.V3_5,
                    extra_classifier_kwargs={"categorical_features_indices": cat_idx},
                    random_state=seed,
                    use_activation_checkpointing=True,
                    **{**ftcfg, "n_finetune_ctx_plus_query_samples": ctx},
                )
                # output_dir=None: NAO grava checkpoint de 2.38 GB (foi o que
                # estourou o disco no kernel anterior).
                m.fit(X.iloc[tri], y[tri], output_dir=None)
                pv = m.predict_proba(X.iloc[vai])[:, 1]
                pt = m.predict_proba(Xte)[:, 1]
                del m
                gc.collect()
                torch.cuda.empty_cache()
                return pv, pt, ctx
            except OOM_ERRORS as e:
                last = e
                log(f"      OOM ctx={ctx}: {type(e).__name__}, reduzindo...")
                gc.collect()
                torch.cuda.empty_cache()
        raise last

    summary = {"configs": {}, "per_deck": {}}

    for name, (groups, override) in CONFIGS.items():
        fs = build_features(train, test, groups)
        X, Xte, cat_idx = prep(fs)
        ftcfg = {**FT_DEFAULT, **override}
        log(f"\n=== {name}: {X.shape[1]} features, {len(cat_idx)} categoricas, "
            f"epochs={ftcfg['epochs']} lr={ftcfg['learning_rate']} ===")

        for seed in SEEDS:
            folds, _ = group_folds(train, y, seed)
            oof = np.full(len(y), np.nan)
            test_acc = np.zeros(len(Xte))
            for i, (tri, vai) in enumerate(folds):
                t0 = time.time()
                pv, pt, ctx = fit_fold(X, Xte, cat_idx, tri, vai, seed, ftcfg)
                oof[vai] = pv
                test_acc += pt / len(folds)
                acc = accuracy_score(y[vai], pv > 0.5)
                acc_g = accuracy_score(y[vai][is_g[vai]], pv[is_g[vai]] > 0.5)
                acc_ng = accuracy_score(y[vai][~is_g[vai]], pv[~is_g[vai]] > 0.5)
                rec = {"config": name, "seed": seed, "fold": i, "nfeat": int(X.shape[1]),
                       "ctx": ctx, "acc": round(float(acc), 6),
                       "acc_deckG": round(float(acc_g), 6),
                       "acc_notG": round(float(acc_ng), 6),
                       "secs": round(time.time() - t0, 1)}
                append(rec)
                log(f"  s{seed} f{i}: acc {acc:.5f} | G {acc_g:.4f} | fora {acc_ng:.4f} "
                    f"({rec['secs']:.0f}s, ctx={ctx})")

            np.save(WORK / f"oof_{name}_s{seed}.npy", oof)
            np.save(WORK / f"test_{name}_s{seed}.npy", test_acc)
            full = accuracy_score(y, oof > 0.5)
            full_g = accuracy_score(y[is_g], oof[is_g] > 0.5)
            full_ng = accuracy_score(y[~is_g], oof[~is_g] > 0.5)
            append({"config": name, "seed": seed, "fold": -1, "nfeat": int(X.shape[1]),
                    "ctx": None, "acc": round(float(full), 6),
                    "acc_deckG": round(float(full_g), 6),
                    "acc_notG": round(float(full_ng), 6), "secs": 0})
            log(f"  ==> {name} s{seed}: OOF {full:.6f} | G {full_g:.4f} | fora {full_ng:.4f}")

    # ---- agregacao -------------------------------------------------------
    rows = [json.loads(l) for l in RESULTS.read_text().splitlines() if l.strip()]
    full = [r for r in rows if r["fold"] == -1]
    log("\n=== OOF por config (media das seeds) ===")
    for name in CONFIGS:
        v = [r for r in full if r["config"] == name]
        if not v:
            continue
        accs = np.array([r["acc"] for r in v])
        gs = np.array([r["acc_deckG"] for r in v])
        ngs = np.array([r["acc_notG"] for r in v])
        summary["configs"][name] = {
            "nfeat": v[0]["nfeat"],
            "acc_mean": float(accs.mean()), "acc_sd": float(accs.std(ddof=1)) if len(v) > 1 else 0.0,
            "deckG_mean": float(gs.mean()), "notG_mean": float(ngs.mean()),
            "per_seed": [float(x) for x in accs],
        }
        log(f"  {name:<9} nfeat={v[0]['nfeat']:>2} OOF {accs.mean():.6f} "
            f"(sd {accs.std(ddof=1) if len(v)>1 else 0:.6f}) | "
            f"deckG {gs.mean():.4f} | fora {ngs.mean():.4f}")

    # pareado por linha entre configs, na mesma seed
    log("\n=== delta pareado por linha (mesma seed) ===")
    for a in CONFIGS:
        for b in CONFIGS:
            if a >= b:
                continue
            deltas = []
            for seed in SEEDS:
                fa, fb = WORK / f"oof_{a}_s{seed}.npy", WORK / f"oof_{b}_s{seed}.npy"
                if not (fa.exists() and fb.exists()):
                    continue
                oa, ob = np.load(fa), np.load(fb)
                if np.isnan(oa).any() or np.isnan(ob).any():
                    continue
                deltas.append(float(((oa > 0.5) == y).mean() - ((ob > 0.5) == y).mean()))
            if not deltas:
                continue
            d = np.array(deltas)
            log(f"  {a} - {b}: {d.mean():+.6f} por seed {np.round(d, 6).tolist()}")
            summary.setdefault("paired", {})[f"{a}-{b}"] = {
                "mean": float(d.mean()), "per_seed": [float(x) for x in d]}

    (WORK / "ft42_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    # ---- submission com o melhor config --------------------------------
    best = max(summary["configs"], key=lambda k: summary["configs"][k]["acc_mean"])
    log(f"\nmelhor config: {best} ({summary['configs'][best]['acc_mean']:.6f})")

    groups, override = CONFIGS[best]
    fs = build_features(train, test, groups)
    X, Xte, cat_idx = prep(fs)
    ftcfg = {**FT_DEFAULT, **override}
    tri = np.arange(len(y))
    pt, _, ctx = fit_fold(X, Xte, cat_idx, tri, tri[:10], SEEDS[0], ftcfg)
    pred = pt > 0.5
    pd.DataFrame({"PassengerId": test.PassengerId, "Transported": pred}).to_csv(
        WORK / "submission.csv", index=False)
    np.save(WORK / "test_prob_best.npy", pt)
    log(f"submission.csv escrito ({best}, ctx={ctx}) | "
        f"positivos {pred.mean():.4f} | deck G {pred[(test_deck=='G').to_numpy()].mean():.4f}")
    summary["best_config"] = best
    (WORK / "ft42_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        (WORK / "ft42_error.json").write_text(
            json.dumps({"trace": traceback.format_exc()[-4000:]}, indent=2))
        raise
