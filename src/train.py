"""Treino dos tres GBDTs e medicao de CV por modelo (FASE 4).

Os tres modelos usam as MESMAS dobras (StratifiedKFold, mesmas seeds) e as
MESMAS features. A comparacao reporta media, desvio, e o IC95 da diferenca
pareada contra o melhor modelo — superioridade sem sobreposicao de intervalo
nao e superioridade.

Saida: reports/models.csv
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from cv import CVResult, make_folds, paired_test
from features import BASELINE_GROUPS, build_features

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
OUT = ROOT / "reports" / "models.csv"
SEEDS = [42, 7, 2024]


@dataclass
class ModelSpec:
    name: str
    factory: object
    params: dict


def build_models(seed: int) -> list[ModelSpec]:
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostClassifier

    lgb_params = dict(
        n_estimators=200, learning_rate=0.05, num_leaves=31,
        colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
        min_child_samples=20, cat_smooth=10, cat_l2=10,
        random_state=seed, verbose=-1,
    )
    xgb_params = dict(
        n_estimators=400, learning_rate=0.05, max_depth=6,
        colsample_bytree=0.8, subsample=0.8, min_child_weight=3,
        reg_lambda=1.0, random_state=seed, eval_metric="logloss",
        tree_method="hist", enable_categorical=True,
    )
    cat_params = dict(
        iterations=600, learning_rate=0.05, depth=6,
        l2_leaf_reg=3.0, random_seed=seed, verbose=0,
        allow_writing_files=False,
    )

    return [
        ModelSpec("lightgbm", lambda: lgb.LGBMClassifier(**lgb_params), lgb_params),
        ModelSpec("xgboost", lambda: xgb.XGBClassifier(**xgb_params), xgb_params),
        ModelSpec("catboost", lambda: CatBoostClassifier(**cat_params), cat_params),
    ]


def prepare_for_model(X: pd.DataFrame, kind: str) -> pd.DataFrame:
    """XGBoost nao aceita category do pandas com NaN da mesma forma; normaliza."""
    if kind == "xgboost":
        X = X.copy()
        for c in X.columns:
            if str(X[c].dtype) == "category":
                X[c] = X[c].cat.codes.astype(float)
                X.loc[X[c] < 0, c] = np.nan
        return X
    if kind == "catboost":
        # CatBoost trata NaN nativo em numericas; categoricas viram string e sao
        # declaradas em cat_features (ver evaluate_model). Manter o NaN como a
        # string "nan" evita que o Pool tente converte-la para float.
        X = X.copy()
        for c in X.columns:
            if str(X[c].dtype) == "category":
                X[c] = X[c].astype(str).fillna("nan")
        return X
    return X


def evaluate_model(spec: ModelSpec, X, y, seed: int) -> CVResult:
    scores = []
    for tri, vai in make_folds(y, seed):
        Xtr = prepare_for_model(X.iloc[tri], spec.name)
        Xva = prepare_for_model(X.iloc[vai], spec.name)
        model = spec.factory()
        if spec.name == "catboost":
            # Colunas categoricas no pool: as que vieram de category no X original.
            cat_cols = [c for c in X.columns if str(X[c].dtype) == "category"]
            model.fit(Xtr, y[tri], cat_features=cat_cols)
        else:
            model.fit(Xtr, y[tri])
        scores.append(float(accuracy_score(y[vai], model.predict(Xva))))
    return CVResult(name=f"{spec.name}_s{seed}", fold_scores=scores)


def main() -> int:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    y = fs.y

    per_model: dict[str, list[CVResult]] = {}
    rows = []
    params_dump = {}

    for seed in SEEDS:
        for spec in build_models(seed):
            r = evaluate_model(spec, fs.X_train, y, seed)
            per_model.setdefault(spec.name, []).append(r)
            params_dump[spec.name] = spec.params
            rows.append(
                dict(
                    model=spec.name, seed=seed,
                    cv_mean=round(r.mean, 5), cv_std=round(r.std, 5),
                )
            )
            print(f"seed {seed} {spec.name:9s} {r.mean:.5f} +/- {r.std:.5f}")

    # Agregado por modelo (todas as dobras de todas as seeds).
    agg = {m: CVResult(m, [s for r in rs for s in r.fold_scores]) for m, rs in per_model.items()}
    best_name = max(agg, key=lambda m: agg[m].mean)
    print(f"\nmelhor: {best_name} {agg[best_name].mean:.5f} +/- {agg[best_name].std:.5f}")

    summary = []
    for name, r in agg.items():
        t = paired_test(agg[best_name], r) if name != best_name else None
        summary.append(
            dict(
                model=name,
                cv_mean=round(r.mean, 5),
                cv_std=round(r.std, 5),
                n_folds=len(r.fold_scores),
                seeds=",".join(map(str, SEEDS)),
                delta_vs_best=0.0 if t is None else round(t["delta"], 5),
                ci95_low=0.0 if t is None else round(t["ci95"][0], 5),
                ci95_high=0.0 if t is None else round(t["ci95"][1], 5),
                p_value=1.0 if t is None else round(t["p_value"], 4),
                significantly_worse=bool(t and t["sig"] and t["delta"] < 0),
            )
        )

    df = pd.DataFrame(summary).sort_values("cv_mean", ascending=False)
    df.to_csv(OUT, index=False)
    print(df.to_string(index=False))
    print(f"\nescrito: {OUT}")

    (ROOT / "reports" / "models_params.json").write_text(
        json.dumps(params_dump, indent=1, default=str) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
