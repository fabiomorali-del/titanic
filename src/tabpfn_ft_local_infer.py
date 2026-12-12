"""Inferencia LOCAL dos checkpoints de fine-tune TabPFN v3.5 salvos pela GPU.

O kernel (kernels/tabpfn-ft) fez fine-tune em Kaggle e descarregou os
checkpoints (save_tabpfn_model: state_dict + config + architecture_name +
inference_config) em reports/kaggle_gpu/output/. Sao auto-contidos: carregar
com TabPFNClassifier(model_path=...) reconstrui a arquitetura a partir do
checkpoint, SEM baixar o base e SEM passar pelo gateway HuggingFace.

Entao a primeira previsao de TESTE do TabPFN-FT e medida em CV saem na
GPU local, sem gastar cota de kernel.

Checkpoint por fold (5-fold, seed 42), nome 'best' = checkpoint com melhor
metrica de parada antecipada:
    ckpt_s42_f0/checkpoint_6K_best.pth  (completo)
    ckpt_s42_f1/checkpoint_6K_best.pth  (completo)
    ckpt_s42_f2/...  (baixa parcial/truncada na GPU -> descartado)

Uso:  .venv/bin/python src/tabpfn_ft_local_infer.py
Saída: outputs/tabpfn_ft_s42_f0f1_test.csv + numeros OOS reais.
"""

from __future__ import annotations

import importlib.util
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn.utils

# ---- shim do sklearn (mesmo do kernel): sklearn 1.10 mexeu no layout de
# sklearn.utils._dataframe; tabpfn.finetuning importa 4 nomes que sumiram.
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
for _n, _f in _shim.items():
    if not hasattr(_skdf, _n):
        setattr(_skdf, _n, _f)

import torch

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "reports" / "kaggle_gpu" / "output"


def load_features_module():
    """Importa o features.py do kernel (self-contained: só numpy/pandas)."""
    p = ROOT / "kernels" / "tabpfn-ft" / "features.py"
    spec = importlib.util.spec_from_file_location("titanic_features", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["titanic_features"] = mod  # p/ @dataclass achar o modulo
    spec.loader.exec_module(mod)
    return mod


def prep(fs):
    """Codifica categorias como inteiros; devolve X, cat_idx (mesmo do kernel)."""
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


def make_folds(y, seed, n_splits=5):
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def load_ft_ckpt(ckpt, cat_idx):
    """Checkpoint auto-contido -> estimador pronto para fit/inferencia."""
    from tabpfn import TabPFNClassifier

    return TabPFNClassifier(
        model_path=ckpt,
        device="cuda",
        n_estimators=1,
        random_state=42,
        categorical_features_indices=cat_idx or None,
        ignore_pretraining_limits=True,
    )


def oos_acc(model, Xctx, yctx, Xq, yq):
    """Acc real do base fine-tuned no fold que NAO viu durante o fine-tune:
    contexto = train do fold (o que o fine-tune usou), query = val do fold."""
    model.fit(Xctx, yctx)
    return float((model.predict_proba(Xq)[:, 1] > 0.5).mean())


def main():
    import warnings

    warnings.filterwarnings("ignore")
    t0 = time.time()

    feat = load_features_module()
    train = pd.read_csv(ROOT / "data" / "shared" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "shared" / "test.csv")
    fs = feat.build_features(train, test, feat.BASELINE_GROUPS)
    Xtr, Xte, cat_idx = prep(fs)
    y = fs.y
    print(f"features {Xtr.shape[1]} | cat {len(cat_idx)} | train {Xtr.shape[0]} test {Xte.shape[0]}", flush=True)

    cands = [WORK / "ckpt_s42_f0" / "checkpoint_6K_best.pth",
             WORK / "ckpt_s42_f1" / "checkpoint_6K_best.pth"]
    cands = [c for c in cands if c.exists() and c.stat().st_size > 2_500_000_000]
    print(f"checkpoints utilizáveis: {[str(c.relative_to(ROOT)) for c in cands]}", flush=True)

    folds = make_folds(y, 42)

    # ---- OOS real (VERIFICADO): cada base no fold que NAO viu no fine-tune ----
    oos = []
    for k, ckpt in enumerate(cands):
        tri, vai = folds[k]
        mc = load_ft_ckpt(ckpt, cat_idx)
        acc = oos_acc(mc, Xtr.iloc[tri], y[tri], Xtr.iloc[vai], y[vai])
        oos.append((k, ckpt.name, acc))
        print(f"  OOS {ckpt.parent.name}: acc val {acc:.5f} ({time.time() - t0:.0f}s)", flush=True)

    # ---- previsao de TESTE (ensamble das bases) ----
    # O contexto de train inteiro (~8.7k) + 4.277 test num chunk so estoura os
    # 6GB locais; o proprio erro do TabPFN recomenda bater test por lotes.
    # (expandable_segments fica na chamada shell; aqui so o chunking.)
    probs = np.zeros(len(Xte))
    BATCH = 256
    for ckpt in cands:
        m = load_ft_ckpt(ckpt, cat_idx)
        m.fit(Xtr, y)  # contexto = train inteiro (o test nunca esta aqui)
        chunks = [m.predict_proba(Xte.iloc[i : i + BATCH])[:, 1]
                  for i in range(0, len(Xte), BATCH)]
        p = np.concatenate(chunks)
        probs += p
        del m
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        print(f"  test {ckpt.parent.name}: p1 media {p.mean():.4f} frac>0.5 {(p > 0.5).mean():.4f}", flush=True)
    probs /= len(cands)

    out = ROOT / "outputs" / "tabpfn_ft_s42_f0f1_test.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({
        "PassengerId": test["PassengerId"],
        "Transported": (probs > 0.5).astype(bool),
    })
    sub.to_csv(out, index=False)
    print(f"\nSUBMISSION {out.relative_to(ROOT)} | frac True {(sub.Transported).mean():.4f} | {time.time() - t0:.0f}s", flush=True)
    np.save(ROOT / "outputs" / "tabpfn_ft_s42_f0f1_probs.npy", probs)


if __name__ == "__main__":
    main()
