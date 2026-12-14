"""Job do Colab: TabPFN v3.5 fine-tuned por dobra (eixo D do projeto Titanic).

Desenhado para o plugin hermes-colab: le TABPFN_TOKEN do ambiente, escreve
progresso em HERMES_PROGRESS e salva checkpoints por dobra em
$HERMES_COLAB_OUTPUT_DIR para sobreviver a uma VM reclamada (HERMES_COLAB_RESUME=1).

Mesmo desenho de src/tabpfn_finetune_probe.py: 3 seeds x 5 dobras, CatBoost
como referencia, TabPFN v3.5 fine-tuned dentro da dobra (OOF honesto), teste
pareado Nadeau-Bengio contra o MDE pre-registrado de 0.005119.

Saidas (em $HERMES_COLAB_OUTPUT_DIR):
    state.json        progresso (permite retomar)
    oof.npz           probabilidades OOF por seed
    resultado.json    per_seed + testes pareados + veredito
    submission.csv    predicao do test com o melhor braco
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(os.environ.get("HERMES_COLAB_OUTPUT_DIR", "outputs"))
OUT.mkdir(parents=True, exist_ok=True)
RESUME = os.environ.get("HERMES_COLAB_RESUME") == "1"
STATE = OUT / "state.json"

def _find_data() -> Path:
    """Resolve o diretorio dos CSVs nos dois layouts possiveis."""
    env = os.environ.get("TITANIC_DATA")
    if env:
        return Path(env)
    for cand in (Path("data"), Path("data/shared"), Path(__file__).parent / "data",
                 Path(__file__).parent / "data/shared"):
        if (cand / "train.csv").exists():
            return cand
    raise FileNotFoundError("train.csv nao encontrado")


DATA = _find_data()
SEEDS = [42, 7, 2024]
MDE_R1 = 0.005119


def progress(step: int, total: int, label: str) -> None:
    print(f"HERMES_PROGRESS {json.dumps({'step': step, 'total': total, 'label': label})}",
          flush=True)


def log(msg: str) -> None:
    print(msg, flush=True)


# --- shim: tabpfn 10.3 importa is_pandas_df, removido no sklearn 1.10 ------
import sklearn.utils  # noqa: E402

try:
    import sklearn.utils._dataframe as _skdf
except ModuleNotFoundError:
    _skdf = types.ModuleType("sklearn.utils._dataframe")
    sys.modules["sklearn.utils._dataframe"] = _skdf
    sklearn.utils._dataframe = _skdf

for _n, _f in {
    "is_pandas_df": lambda X: isinstance(X, pd.DataFrame),
    "is_df_or_series": lambda X: isinstance(X, (pd.DataFrame, pd.Series, pd.Index)),
    "is_pandas_df_or_series": lambda X: isinstance(X, (pd.DataFrame, pd.Series, pd.Index)),
    "is_polars_df": lambda X: hasattr(X, "collect_schema"),
    "is_polars_df_or_series": lambda X: hasattr(X, "collect_schema"),
    "is_pyarrow_data": lambda X: hasattr(X, "to_pandas"),
}.items():
    if not hasattr(_skdf, _n):
        setattr(_skdf, _n, _f)

import torch  # noqa: E402
from catboost import CatBoostClassifier  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import accuracy_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from tabpfn.constants import ModelVersion  # noqa: E402
from tabpfn.errors import TabPFNCUDAOutOfMemoryError  # noqa: E402
from tabpfn.finetuning import FinetunedTabPFNClassifier  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from features import BASELINE_GROUPS, build_features  # noqa: E402

HAS_TOKEN = bool(os.environ.get("TABPFN_TOKEN"))
if not HAS_TOKEN:
    # O arquivo viaja no bundle (gitignored, chmod 600) mas nada setava a env:
    # o braco TabPFN era PULADO em silencio e o job terminava "succeeded" com
    # CatBoost apenas. Foi exatamente o que aconteceu no run 20261214-005359.
    for _cand in (Path(__file__).parent / "tabpfn_token.txt",
                  Path(__file__).parent / ".tabpfn_tok",
                  Path("/content/colab_job/tabpfn_token.txt")):
        try:
            if _cand.exists() and _cand.read_text().strip():
                os.environ["TABPFN_TOKEN"] = _cand.read_text().strip()
                HAS_TOKEN = True
                break
        except OSError:
            pass
USE_GPU = torch.cuda.is_available()
# TabPFNCUDAOutOfMemoryError NAO herda de torch.cuda.OutOfMemoryError (LICOES #54)
OOM = (torch.cuda.OutOfMemoryError, TabPFNCUDAOutOfMemoryError)

CB = dict(iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
          verbose=0, allow_writing_files=False)
# Receita FT_FULL do probe (src/tabpfn_finetune_probe.py:56) - identica, sem
# n_estimators reduzidos: aqueles so valem no modo smoke.
#
# Parametrizavel por ambiente (FT_LR / FT_VAL_SPLIT) para validar em 3 seeds x
# 5 dobras um achado de sweep de dobra unica SEM editar o arquivo a cada vez.
# Motivo: o sweep_ft.py mede 1 dobra fixa; um delta de +0.0069 la' nao vale
# nada ate' passar pelo pareado Nadeau-Bengio aqui (LICOES #179: um preliminar
# de +0.0016 virou -0.0053 em 10 particoes).
FT = dict(epochs=30,
          learning_rate=float(os.environ.get("FT_LR", 1e-5)),
          early_stopping=True,
          early_stopping_patience=8,
          validation_split_ratio=float(os.environ.get("FT_VAL_SPLIT", 0.2)))
# n_estimators: se FT_N_EST for setado, treina/valida/infere todos com o mesmo
# valor (silencia o aviso do use_fixed_preprocessing_seed e alinha o que o
# early-stopping ve com o que a inferencia usa). Foi o unico positivo do sweep
# de dobra unica (n_est_all_4 = 0.82979) e e' a receita do LB 0.82277; falta
# validar em 3 seeds x 5 dobras.
_n_est = os.environ.get("FT_N_EST", "").strip()
if _n_est:
    FT["n_estimators_finetune"] = int(_n_est)
    FT["n_estimators_validation"] = int(_n_est)
    FT["n_estimators_final_inference"] = int(_n_est)
log(f"FT recipe: lr={FT['learning_rate']} val_split={FT['validation_split_ratio']} "
    f"n_est={_n_est or 'default(2/8)'}")


def make_folds(y, seed, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def prep(fs):
    Xtr, Xte = fs.X_train.copy(), fs.X_test.copy()
    cat_idx = []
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


def load_state() -> dict:
    if RESUME and STATE.exists():
        try:
            return json.loads(STATE.read_text())
        except json.JSONDecodeError:
            pass
    return {"cat": {}, "ft": {}, "done_cat": [], "done_ft": []}


def save_state(st: dict) -> None:
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2))
    os.replace(tmp, STATE)


def main() -> int:
    st = load_state()
    log(f"resume={RESUME} | gpu={USE_GPU} | token={HAS_TOKEN}")

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    Xtr, Xte, cat_idx = prep(fs)
    y = fs.y
    folds = {s: make_folds(y, s) for s in SEEDS}
    log(f"X {Xtr.shape} | cat {len(cat_idx)} | y {y.shape}")

    total = len(SEEDS) * 5 * (2 if (HAS_TOKEN and USE_GPU) else 1)
    step = len(st["done_cat"]) + len(st["done_ft"])

    # ---- braco A: CatBoost (referencia) ----
    oof_cat = {}
    for seed in SEEDS:
        key = f"cat_{seed}"
        if key in st["cat"]:
            oof_cat[seed] = np.array(st["cat"][key])
            continue
        p = np.full(len(y), np.nan)
        for tri, vai in folds[seed]:
            m = CatBoostClassifier(random_seed=seed, **CB)
            m.fit(Xtr.iloc[tri], y[tri])
            p[vai] = m.predict_proba(Xtr.iloc[vai])[:, 1]
        oof_cat[seed] = p
        st["cat"][key] = p.tolist()
        st["done_cat"].append(key)
        save_state(st)
        step += 1
        acc = accuracy_score(y, p > 0.5)
        progress(step, total, f"catboost seed {seed} acc={acc:.5f}")
        log(f"catboost seed {seed}: {acc:.5f}")

    # ---- braco B: TabPFN v3.5 fine-tuned ----
    oof_ft = {}
    if HAS_TOKEN and USE_GPU:
        p_dev = torch.cuda.get_device_properties(0)
        log(f"GPU: {torch.cuda.get_device_name(0)} {p_dev.total_memory/1e9:.1f} GB")
        for seed in SEEDS:
            key = f"ft_{seed}"
            if key in st["ft"]:
                oof_ft[seed] = np.array(st["ft"][key])
                continue
            p = np.full(len(y), np.nan)
            for i, (tri, vai) in enumerate(folds[seed]):
                t0 = time.time()
                done = False
                for ctx in (50_000, 16_384, 8_192, 4_096):
                    try:
                        m = FinetunedTabPFNClassifier(
                            device="cuda", model_version=ModelVersion.V3_5,
                            extra_classifier_kwargs={"categorical_features_indices": cat_idx},
                            random_state=seed, use_activation_checkpointing=True,
                            **{**FT, "n_finetune_ctx_plus_query_samples": ctx})
                        m.fit(Xtr.iloc[tri], y[tri])
                        p[vai] = m.predict_proba(Xtr.iloc[vai])[:, 1]
                        del m
                        done = True
                        log(f"  s{seed} f{i} ctx={ctx} acc="
                            f"{accuracy_score(y[vai], p[vai] > 0.5):.5f} "
                            f"{time.time() - t0:.0f}s")
                        break
                    except OOM as e:
                        log(f"  OOM ctx={ctx} ({type(e).__name__}), reduzindo")
                        import gc
                        gc.collect()
                        torch.cuda.empty_cache()
                if not done:
                    raise RuntimeError(f"fold {i} seed {seed}: nao coube em nenhum ctx")
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                step += 1
                progress(step, total, f"ft seed {seed} fold {i + 1}/5")
            oof_ft[seed] = p
            st["ft"][key] = p.tolist()
            st["done_ft"].append(key)
            save_state(st)
            acc = accuracy_score(y, p > 0.5)
            log(f"finetune seed {seed}: {acc:.5f}")
    else:
        # NAO terminar "succeeded" sem o braco que o job existe para medir.
        # O run 20261214-005359 fez exatamente isso: reportou exit 0 entregando
        # so' CatBoost (0.81594), que e' 0.013 abaixo do baseline FT.
        log("ABORTANDO: braco TabPFN indisponivel "
            f"(token={HAS_TOKEN}, gpu={USE_GPU}). Sem ele o job nao mede o "
            "que se propos; recusando entregar CatBoost como resultado.")
        return 3

    # ---- analise pareada ----
    def nb_paired(d, n_tr, n_te):
        n = len(d)
        se = math.sqrt(float(d.var(ddof=1)) * (1.0 / n + n_te / n_tr))
        t = float(d.mean() / se) if se > 0 else 0.0
        return {"mean": float(d.mean()), "se_corrected": se, "t": t,
                "p_value": float(2 * stats.t.sf(abs(t), df=n - 1)),
                "ci95_corrected": [float(d.mean() - 1.96 * se),
                                   float(d.mean() + 1.96 * se)]}

    def verdict(mu, lo):
        if mu < 0:
            return "sai"
        if mu >= MDE_R1:
            return "entra" if lo > 0 else "inconclusivo"
        return "inconclusivo"

    res = {"seeds": SEEDS, "n": int(len(y)), "has_token": HAS_TOKEN,
           "used_gpu": bool(USE_GPU), "per_seed": {}}
    if oof_ft:
        for seed in SEEDS:
            a, b = oof_cat[seed], oof_ft[seed]
            msk = ~np.isnan(a) & ~np.isnan(b)
            ac = float(accuracy_score(y[msk], a[msk] > 0.5))
            af = float(accuracy_score(y[msk], b[msk] > 0.5))
            ab = float(accuracy_score(y[msk], (a[msk] + b[msk]) / 2 > 0.5))
            ea, eb = (a[msk] > 0.5) != y[msk], (b[msk] > 0.5) != y[msk]
            res["per_seed"][str(seed)] = {
                "acc_catboost": round(ac, 5), "acc_ft": round(af, 5),
                "delta_ft": round(af - ac, 5), "delta_blend": round(ab - ac, 5),
                "jaccard_errors": round(float((ea & eb).sum()
                                              / max((ea | eb).sum(), 1)), 4),
                "oracle_pair": round(float(1 - (ea & eb).sum() / msk.sum()), 5)}
            log(f"seed {seed}: cat {ac:.5f} | ft {af:.5f} | delta {af - ac:+.5f}")

        d_ft = np.array([res["per_seed"][str(s)]["delta_ft"] for s in SEEDS])
        d_bl = np.array([res["per_seed"][str(s)]["delta_blend"] for s in SEEDS])
        n_tr, n_te = len(y) - len(y) // 5, len(y) // 5
        t_ft, t_bl = nb_paired(d_ft, n_tr, n_te), nb_paired(d_bl, n_tr, n_te)
        res.update({"paired_ft": t_ft, "paired_blend": t_bl,
                    "mde_corrected_r1": MDE_R1,
                    "verdict_ft": verdict(t_ft["mean"], t_ft["ci95_corrected"][0]),
                    "verdict_blend": verdict(t_bl["mean"], t_bl["ci95_corrected"][0])})
        log(f"pareado ft    : {t_ft['mean']:+.5f} IC95 {t_ft['ci95_corrected']} "
            f"p {t_ft['p_value']:.4f} -> {res['verdict_ft']}")
        log(f"pareado blend : {t_bl['mean']:+.5f} p {t_bl['p_value']:.4f} "
            f"-> {res['verdict_blend']}")
        log(f"MDE80 corrigido: {MDE_R1:.5f}")

    np.savez(OUT / "oof.npz",
             **{f"cat_{s}": v for s, v in oof_cat.items()},
             **{f"ft_{s}": v for s, v in oof_ft.items()}, y=y)
    (OUT / "resultado.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False) + "\n")

    # ---- submission ----
    # Alvo: media de probabilidades dos 3 seeds do FT full-train (OOF 0.82756,
    # medido em reports/blend_formulas_probe.json; superior ao single-seed 0.8263
    # e a qualquer formula de fusao FT x Cat medida no OOF).
    best = (max(SEEDS, key=lambda s: accuracy_score(y, oof_ft[s] > 0.5))
            if oof_ft else SEEDS[0])
    if oof_ft:
        probs, ok_seeds = [], []
        for seed in SEEDS:
            for ctx in (50_000, 16_384, 8_192, 4_096):
                try:
                    m = FinetunedTabPFNClassifier(
                        device="cuda", model_version=ModelVersion.V3_5,
                        extra_classifier_kwargs={"categorical_features_indices": cat_idx},
                        random_state=seed, use_activation_checkpointing=True,
                        n_finetune_ctx_plus_query_samples=ctx, **FT)
                    m.fit(Xtr, y)
                    probs.append(m.predict_proba(Xte)[:, 1])
                    ok_seeds.append(seed)
                    del m
                    log(f"fit final s{seed} ctx={ctx} ok")
                    break
                except OOM:
                    log(f"OOM no fit final s{seed} ctx={ctx}, reduzindo")
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
        if not probs:
            raise RuntimeError("fit final nao coube em nenhum ctx")
        pred = np.mean(probs, axis=0) > 0.5
        tag = (f"tabpfn35-ft-avg-{'+'.join(map(str, ok_seeds))}"
               if len(ok_seeds) > 1 else f"tabpfn35-ft-s{ok_seeds[0]}")
    else:
        m = CatBoostClassifier(random_seed=best, **CB)
        m.fit(Xtr, y)
        pred = m.predict_proba(Xte)[:, 1] > 0.5
        tag = f"catboost-s{best}"

    pd.DataFrame({"PassengerId": test.PassengerId, "Transported": pred}).to_csv(
        OUT / "submission.csv", index=False)
    log(f"submission.csv escrito ({tag})")
    # O oof.npz ja foi gravado no MESMO OUT (linha anterior): o guard de
    # submit_csv.py confere a submissao por provenance de diretorio, sem
    # nenhum arquivo extra.
    progress(total, total, "concluido")
    return 0


if __name__ == "__main__":
    sys.exit(main())
