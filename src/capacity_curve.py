"""Curva de capacidade: a perda e falta de features ou falta de capacidade?

Se o CV sobe com profundidade/iteracoes, o modelo estava underfit e ha sinal
a extrair com o MESMO conjunto de features. Se o CV e plano enquanto o treino
satura, estamos no teto do conjunto de features e o erro restante e ruido.

Complementa reports/bayes_floor.json, que mediu o teto por colisao de features.

Uso: .venv/bin/python src/capacity_curve.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from cv import make_folds
from features import BASELINE_GROUPS, build_features

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
OUT = ROOT / "reports" / "capacity_curve.json"
SEEDS = [42, 7, 2024]

GRID = [
    dict(depth=3, iterations=300),
    dict(depth=4, iterations=400),
    dict(depth=6, iterations=600),
    dict(depth=8, iterations=800),
    dict(depth=10, iterations=1000),
]


def _to_str_cat(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "nan").astype(str)


def evaluate(X: pd.DataFrame, y: np.ndarray, cats: list[str], params: dict) -> tuple[float, float]:
    from catboost import CatBoostClassifier

    cv_scores, tr_scores = [], []
    for seed in SEEDS:
        for tri, vai in make_folds(y, seed):
            model = CatBoostClassifier(
                iterations=params["iterations"], depth=params["depth"],
                learning_rate=0.05, l2_leaf_reg=3.0, random_seed=seed,
                verbose=0, allow_writing_files=False,
            )
            model.fit(X.iloc[tri], y[tri], cat_features=cats)
            cv_scores.append(float(accuracy_score(y[vai], model.predict(X.iloc[vai]))))
            tr_scores.append(float(accuracy_score(y[tri], model.predict(X.iloc[tri]))))
    return float(np.mean(cv_scores)), float(np.mean(tr_scores))


def main() -> int:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    X, y = fs.X_train, fs.y
    cats = [c for c in X.columns if str(X[c].dtype) == "category"]
    X = X.copy()
    for c in cats:
        X[c] = _to_str_cat(X[c])

    rows = []
    print("depth  iters   CV       treino    gap")
    for params in GRID:
        cv, tr = evaluate(X, y, cats, params)
        rows.append(dict(depth=params["depth"], iterations=params["iterations"],
                         cv=round(cv, 5), train=round(tr, 5),
                         gap=round(tr - cv, 5)))
        print(f"{params['depth']:5d} {params['iterations']:6d}  {cv:.5f}  {tr:.5f}  {tr-cv:+.5f}", flush=True)
        OUT.write_text(json.dumps(rows, indent=1) + "\n")

    best = max(rows, key=lambda r: r["cv"])
    base = next(r for r in rows if r["depth"] == 6)
    print(f"\nmelhor CV: depth={best['depth']} {best['cv']:.5f} (depth 6 = {base['cv']:.5f})")
    print(f"ganho de capacidade: {best['cv'] - base['cv']:+.5f}")
    if best["cv"] - base["cv"] < 0.002:
        print("VEREDITO: CV plano com a capacidade -> teto do CONJUNTO DE FEATURES.")
    else:
        print("VEREDITO: CV sobe com capacidade -> havia underfit, ha sinal a extrair.")
    print(f"escrito: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
