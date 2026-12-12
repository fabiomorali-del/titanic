"""Spaceship Titanic - TabPFN v3.5 fine-tuned por dobra (eixo D, comissao IAS).

Roda no Kaggle GPU (T4 16 GB). O fine-tune do v3.5 nao cabe nos 6 GB da GPU
local; aqui cabe.

Desenho (identico ao src/tabpfn_finetune_probe.py local, que e a fonte
canonica do metodo):
  - features = BASELINE_GROUPS (as mesmas do baseline 0.80962)
  - 3 seeds x 5 dobras StratifiedKFold
  - braco A: CatBoost (referencia ja medida)
  - braco B: TabPFN v3.5 FINE-TUNED dentro da dobra (early-stopping com
    split de validacao DENTRO do fold => OOF honesto, so ve labels do fold)
  - teste pareado Nadeau-Bengio sobre a diferenca por seed

Saidas em /kaggle/working:
  - oof.npz (probs por seed/dobra, permite reanalise sem refazer GPU)
  - resultado.json (mesmo shape do probe local)
  - submission.csv (fit em todo o train, predicao no test)

O token NAO fica no codigo: e lido de /kaggle/input/tabpfn-token/token.txt
(ou env TABPFN_TOKEN). Se nao existir, o kernel ainda roda o braco CatBoost
e marca o braco TabPFN como SKIP em vez de falhar.
"""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path("/kaggle/working")
WORK.mkdir(parents=True, exist_ok=True)

# --- dependencias: tabpfn nao vem na imagem do Kaggle --------------------
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--no-input",
     "tabpfn==10.3.0", "catboost", "scikit-learn<1.10"],
    check=True,
)

# O wheel padrao do torch no PyPI e CPU-only. Com GPU habilitada, o Kaggle ja
# traz um torch CUDA na imagem; se o pip o rebaixou, reinstala a build cu12x.
# Sem GPU fisica (nvidia-smi ausente) nao tenta: baixaria ~2.5 GB a toa.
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
        if _r.returncode == 0:
            import importlib

            importlib.reload(torch)
            if torch.cuda.is_available():
                break

# --- token do Prior Labs: secret, nunca hardcoded -------------------------
for cand in [Path("/kaggle/input/tabpfn-token-secret/token.txt"),
             Path("/kaggle/input/tabpfn-token/token.txt")]:
    if cand.exists():
        os.environ["TABPFN_TOKEN"] = cand.read_text().strip()
os.environ["TABPFN_NO_BROWSER"] = "1"

HAS_TOKEN = bool(os.environ.get("TABPFN_TOKEN"))

# --- tabpfn 10.3 importa is_pandas_df, removido no sklearn 1.10 ----------
# Duas defesas, porque o ambiente do Kaggle tem sklearn arbitrario:
#   (a) pip pina scikit-learn<1.10 (que ainda tem os helpers);
#   (b) se ainda faltar, injetamos o modulo/atributos que o tabpfn importa.
import types

import sklearn.utils

try:
    import sklearn.utils._dataframe as _skdf
except ModuleNotFoundError:  # sklearn muito antigo: modulo nem existe
    _skdf = types.ModuleType("sklearn.utils._dataframe")
    import sys as _sys

    _sys.modules["sklearn.utils._dataframe"] = _skdf
    sklearn.utils._dataframe = _skdf

_shim = {
    "is_pandas_df": lambda X: isinstance(X, pd.DataFrame),
    "is_df_or_series": lambda X: isinstance(
        X, (pd.DataFrame, pd.Series, pd.Index)
    ),
    "is_pandas_df_or_series": lambda X: isinstance(
        X, (pd.DataFrame, pd.Series, pd.Index)
    ),
    "is_polars_df": lambda X: hasattr(X, "collect_schema"),
    "is_polars_df_or_series": lambda X: hasattr(X, "collect_schema"),
    "is_pyarrow_data": lambda X: hasattr(X, "to_pandas"),
}
for _name, _fn in _shim.items():
    if not hasattr(_skdf, _name):
        setattr(_skdf, _name, _fn)

from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, "/kaggle/input/spaceship-features-module")
sys.path.insert(0, "/kaggle/working")
from features import BASELINE_GROUPS, build_features

SEEDS = [42, 7, 2024]
MDE_CORRECTED_R1 = 0.005119  # reports/power_check.json

CATBOOST_PARAMS = dict(
    iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
    verbose=0, allow_writing_files=False,
)

FT = dict(
    epochs=30,
    learning_rate=1e-5,
    early_stopping=True,
    early_stopping_patience=8,
    validation_split_ratio=0.2,
    n_finetune_ctx_plus_query_samples=50_000,
    n_estimators_finetune=2,
    n_estimators_validation=2,
    n_estimators_final_inference=8,
)


def make_folds(y, seed, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def prep(fs):
    """Codifica categorias como inteiros; devolve indices categoricos."""
    Xtr, Xte = fs.X_train.copy(), fs.X_test.copy()
    cat_idx = []
    for j, col in enumerate(Xtr.columns):
        if str(Xtr[col].dtype) == "category" or Xtr[col].dtype == object:
            cats = pd.Index(
                sorted(
                    set(Xtr[col].dropna().astype(str))
                    | set(Xte[col].dropna().astype(str))
                )
            )
            mapping = {c: i for i, c in enumerate(cats)}
            Xtr[col] = Xtr[col].astype(str).map(mapping)
            Xte[col] = Xte[col].astype(str).map(mapping)
            cat_idx.append(j)
        else:
            Xtr[col] = pd.to_numeric(Xtr[col], errors="coerce")
            Xte[col] = pd.to_numeric(Xte[col], errors="coerce")
    return Xtr, Xte, cat_idx


def nb_paired(deltas, n_tr, n_te):
    n = len(deltas)
    se_corr = float(math.sqrt(deltas.var(ddof=1) * (1.0 / n + n_te / n_tr)))
    t = float(deltas.mean() / se_corr) if se_corr > 0 else 0.0
    from scipy import stats

    p = float(2 * stats.t.sf(abs(t), df=n - 1))
    return {
        "mean": float(deltas.mean()),
        "se_corrected": se_corr,
        "t": t,
        "p_value": p,
        "ci95_corrected": [
            float(deltas.mean() - 1.96 * se_corr),
            float(deltas.mean() + 1.96 * se_corr),
        ],
    }


def verdict(delta_mean, ci_low, mde):
    if delta_mean < 0:
        return "sai"
    if delta_mean >= mde:
        return "entra" if ci_low > 0 else "inconclusivo"
    return "inconclusivo"


def main():
    train = pd.read_csv("/kaggle/input/spaceship-titanic/train.csv")
    test = pd.read_csv("/kaggle/input/spaceship-titanic/test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    Xtr, Xte, cat_idx = prep(fs)
    y = fs.y
    n_tr, n_te = len(train) - len(train) // 5, len(train) // 5

    print(f"GPU/kernel ok | X {Xtr.shape} | cat {len(cat_idx)} | token={HAS_TOKEN}", flush=True)

    # ---------------- braco A: CatBoost (referencia) ----------------
    oof_cat = {}
    for seed in SEEDS:
        prob = np.full(len(y), np.nan)
        for tri, vai in make_folds(y, seed):
            m = CatBoostClassifier(random_seed=seed, **CATBOOST_PARAMS)
            m.fit(Xtr.iloc[tri], y[tri])
            prob[vai] = m.predict_proba(Xtr.iloc[vai])[:, 1]
        oof_cat[seed] = prob
        print(f"  catboost seed {seed}: acc {accuracy_score(y, prob > 0.5):.5f}", flush=True)

    # ---------------- braco B: TabPFN v3.5 fine-tuned ----------------
    oof_ft = {}
    if HAS_TOKEN and torch.cuda.is_available():
        import gc
        from tabpfn.constants import ModelVersion
        from tabpfn.errors import TabPFNCUDAOutOfMemoryError
        from tabpfn.finetuning import FinetunedTabPFNClassifier

        # TabPFNCUDAOutOfMemoryError herda de TabPFNError, NAO de
        # torch.cuda.OutOfMemoryError (LICOES #54). Filtrar pelo do torch
        # deixa o fallback de memoria morto sem aviso.
        OOM_ERRORS = (torch.cuda.OutOfMemoryError, TabPFNCUDAOutOfMemoryError)

        print(f"cuda: {torch.cuda.get_device_name(0)} | "
              f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)

        for seed in SEEDS:
            prob = np.full(len(y), np.nan)
            for i, (tri, vai) in enumerate(make_folds(y, seed)):
                out = WORK / f"ckpt_s{seed}_f{i}"
                out.mkdir(parents=True, exist_ok=True)
                # T4 tem 16 GB mas o meta-dataset de 50k pode nao caber; cai
                # progressivamente em vez de perder a rodada inteira.
                last = None
                _t0 = time.time()
                for ctx in (50_000, 16_384, 8_192, 4_096):
                    try:
                        m = FinetunedTabPFNClassifier(
                            device="cuda",
                            model_version=ModelVersion.V3_5,
                            extra_classifier_kwargs={"categorical_features_indices": cat_idx},
                            random_state=seed,
                            use_activation_checkpointing=True,
                            **{**FT, "n_finetune_ctx_plus_query_samples": ctx},
                        )
                        m.fit(Xtr.iloc[tri], y[tri], output_dir=out)
                        prob[vai] = m.predict_proba(Xtr.iloc[vai])[:, 1]
                        print(f"  ft s{seed} f{i}: ctx={ctx}", flush=True)
                        break
                    except OOM_ERRORS as e:
                        # TabPFNCUDAOutOfMemoryError NAO herda de
                        # torch.cuda.OutOfMemoryError (MRO: TabPFNError ->
                        # Exception), entao filtrar so pelo do torch deixaria
                        # o fallback morto. Ver LICOES #54.
                        last = e
                        print(f"  OOM ctx={ctx}: {type(e).__name__}, reduzindo...", flush=True)
                        gc.collect()
                        torch.cuda.empty_cache()
                else:
                    raise last
                print(f"  ft seed {seed} fold {i}: acc {accuracy_score(y[vai], prob[vai] > 0.5):.5f} "
                      f"({time.time() - _t0:.0f}s)", flush=True)
                del m
                gc.collect()
                torch.cuda.empty_cache()
            oof_ft[seed] = prob
            print(f"  finetune seed {seed}: acc {accuracy_score(y, prob > 0.5):.5f}", flush=True)
    else:
        print("SEM TOKEN: braco TabPFN pulado.", flush=True)

    np.savez(
        WORK / "oof.npz",
        **{f"cat_{s}": v for s, v in oof_cat.items()},
        **{f"ft_{s}": v for s, v in oof_ft.items()},
        y=y,
    )

    # ---------------- comparacao pareada ----------------
    out = {"seeds": SEEDS, "n": int(len(y)), "n_features": int(Xtr.shape[1]),
           "has_token": HAS_TOKEN, "per_seed": {}}
    if oof_ft:
        per_seed = {}
        for seed in SEEDS:
            p, q = oof_cat[seed], oof_ft[seed]
            mask = ~np.isnan(p) & ~np.isnan(q)
            acc_c = float(accuracy_score(y[mask], p[mask] > 0.5))
            acc_f = float(accuracy_score(y[mask], q[mask] > 0.5))
            ea, eb = (p[mask] > 0.5) != y[mask], (q[mask] > 0.5) != y[mask]
            oracle = float(1 - (ea & eb).sum() / mask.sum())
            acc_b = float(accuracy_score(y[mask], (p[mask] + q[mask]) / 2 > 0.5))
            per_seed[seed] = {
                "acc_catboost": round(acc_c, 5),
                "acc_ft": round(acc_f, 5),
                "delta_ft": round(acc_f - acc_c, 5),
                "delta_blend": round(acc_b - acc_c, 5),
                "jaccard_errors": round(float((ea & eb).sum() / max((ea | eb).sum(), 1)), 4),
                "oracle_pair": round(oracle, 5),
            }
            print(f"  seed {seed}: cat {acc_c:.5f} | ft {acc_f:.5f} "
                  f"| delta {acc_f - acc_c:+.5f} | Jaccard "
                  f"{per_seed[seed]['jaccard_errors']:.3f} | oraculo {oracle:.5f}", flush=True)

        d = np.array([per_seed[s]["delta_ft"] for s in SEEDS])
        db = np.array([per_seed[s]["delta_blend"] for s in SEEDS])
        t_ft, t_bl = nb_paired(d, n_tr, n_te), nb_paired(db, n_tr, n_te)
        out["per_seed"] = {str(k): v for k, v in per_seed.items()}
        out["paired_ft"], out["paired_blend"] = t_ft, t_bl
        out["mde_corrected_r1"] = MDE_CORRECTED_R1
        out["verdict_ft"] = verdict(t_ft["mean"], t_ft["ci95_corrected"][0], MDE_CORRECTED_R1)
        out["verdict_blend"] = verdict(t_bl["mean"], t_bl["ci95_corrected"][0], MDE_CORRECTED_R1)
        print(f"\npareado ft: {t_ft['mean']:+.5f} IC95 {t_ft['ci95_corrected']} "
              f"p {t_ft['p_value']:.4f} -> {out['verdict_ft']}", flush=True)
        print(f"MDE80 corrigido {MDE_CORRECTED_R1:.5f}", flush=True)

    (WORK / "resultado.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")

    # ---------------- submission (fit em todo o train) ----------------
    best_seed = SEEDS[0]
    if oof_ft:
        best_seed = max(SEEDS, key=lambda s: accuracy_score(y, oof_ft[s] > 0.5))
        m = FinetunedTabPFNClassifier(
            device="cuda", model_version=ModelVersion.V3_5,
            extra_classifier_kwargs={"categorical_features_indices": cat_idx},
            random_state=best_seed, use_activation_checkpointing=True, **FT,
        )
        m.fit(Xtr, y, output_dir=WORK / "ckpt_full")
        pred = m.predict_proba(Xte)[:, 1] > 0.5
        tag = f"tabpfn35-ft-s{best_seed}"
    else:
        m = CatBoostClassifier(random_seed=best_seed, **CATBOOST_PARAMS)
        m.fit(Xtr, y)
        pred = m.predict_proba(Xte)[:, 1] > 0.5
        tag = f"catboost-s{best_seed}"

    pd.DataFrame({"PassengerId": test.PassengerId, "Transported": pred}).to_csv(
        WORK / "submission.csv", index=False
    )
    print(f"submission.csv escrito ({tag})", flush=True)


if __name__ == "__main__":
    main()
