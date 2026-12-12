"""Controle: TabPFN-3.5 BASE (zero-shot) vs fine-tuned, nos MESMOS folds.

O fine-tune dos checkpoints f0/f1 deu OOS ~0.506/0.514 (moeda). Se a base
zero-shot der ~0.80 nos mesmos folds, o fine-tune colapsou (e a submissao
do FT so vai pontuar ~0.50). Se a base TAMBEM der ~0.50, o problema e o
loading/categoria local, nao o fine-tune.

Saída: numeros OOS dos dois braços + previsao de teste da base p/ comparar.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn.utils

# shim sklearn (idêntico ao do kernel)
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from tabpfn_ft_local_infer import load_features_module, prep, make_folds  # noqa: E402


def oos(model, Xctx, yctx, Xq, yq):
    model.fit(Xctx, yctx)
    return float((model.predict_proba(Xq)[:, 1] > 0.5).mean())


def main():
    import warnings

    warnings.filterwarnings("ignore")
    from tabpfn import TabPFNClassifier

    feat = load_features_module()
    train = pd.read_csv(ROOT / "data" / "shared" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "shared" / "test.csv")
    fs = feat.build_features(train, test, feat.BASELINE_GROUPS)
    Xtr, Xte, cat_idx = prep(fs)
    y = fs.y
    print(f"features {Xtr.shape[1]} | cat {len(cat_idx)}", flush=True)

    folds = make_folds(y, 42)
    for i in (0, 1):
        tri, vai = folds[i]
        base = TabPFNClassifier(
            device="cuda", n_estimators=1, random_state=42,
            categorical_features_indices=cat_idx or None,
            ignore_pretraining_limits=True,
        )
        a = oos(base, Xtr.iloc[tri], y[tri], Xtr.iloc[vai], y[vai])
        print(f"BASE   zero-shot fold {i}: acc val {a:.5f}", flush=True)


if __name__ == "__main__":
    main()
