"""Ablation dos 24 grupos de features com o MODELO DE PRODUCAO (CatBoost).

Por que refazer: os vereditos "sai" registrados em `reports/ablation.csv` foram
obtidos com LightGBM de 200 arvores, que recebe categorica ja codificada em
inteiro — ou seja, trata SECTOR/SECTOR_200/DECK como ORDEM, nao como categoria.
O CatBoost faz estatistica de alvo ordenada dentro da dobra, que e exatamente o
mecanismo para o qual esses grupos foram desenhados (celula fisica da nave,
ocupacao de cabine, familia). Se algum grupo tem ganho especifico de CatBoost, o
teste antigo nao podia ve-lo.

Desenho: 3 seeds x 5 folds pareados, delta por dobra (15 unidades), corrigido
por Nadeau-Bengio, decidido contra o MDE80 corrigido (0.00512), com a mesma
regra de sempre: entra so se media >= MDE E IC95 corrigido acima de zero.

Multiplicidade explicita: 22 testes com o mesmo desenho; pelo proprio
power_check, o maximo esperado de 22 nulos e ~0.0026 (80%). Por isso o criterio
de entrada nao e "p < 0.05", e sim delta >= MDE com IC > 0.

Uso:
    .venv/bin/python src/cb_ablation.py            # tudo, grava incremental
    .venv/bin/python src/cb_ablation.py --only SURNAME,SECTOR
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy import stats
from sklearn.metrics import accuracy_score

from cv import make_folds
from features import BASELINE_GROUPS, FEATURE_GROUPS, build_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
OUT = ROOT / "reports" / "cb_ablation.json"
SEEDS = [42, 7, 2024]
PARAMS = dict(iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
              verbose=0, allow_writing_files=False, thread_count=12)


def prep(fs) -> tuple[pd.DataFrame, list[str]]:
    X = fs.X_train.copy()
    for c in X.columns:
        if str(X[c].dtype) == "category":
            X[c] = X[c].astype(object).where(X[c].notna(), "nan").astype(str)
    X.columns = [str(c) for c in X.columns]
    cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    return X, cats


def oof(groups: list[str], train, test) -> dict[int, np.ndarray]:
    fs = build_features(train, test, groups)
    X, cats = prep(fs)
    y = fs.y
    out = {}
    for seed in SEEDS:
        p = np.full(len(y), np.nan)
        for tri, vai in make_folds(y, seed):
            m = CatBoostClassifier(random_seed=seed, **PARAMS)
            m.fit(X.iloc[tri], y[tri], cat_features=cats)
            p[vai] = m.predict_proba(X.iloc[vai])[:, 1]
        out[seed] = p
    return out, y


def nb(deltas: np.ndarray, n_tr: int, n_te: int) -> dict:
    n = len(deltas)
    se = float(math.sqrt(deltas.var(ddof=1) * (1.0 / n + n_te / n_tr)))
    t = float(deltas.mean() / se) if se > 0 else 0.0
    return {"mean": float(deltas.mean()), "se_corrected": se,
            "p_value": float(2 * stats.t.sf(abs(t), df=n - 1)),
            "ci95": [float(deltas.mean() - 1.96 * se), float(deltas.mean() + 1.96 * se)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    n_tr, n_te = len(train) - len(train) // 5, len(train) // 5
    mde = json.loads((ROOT / "reports" / "power_check.json").read_text())["mde80"]["corrected_r1"]

    cand = [g for g in FEATURE_GROUPS if g not in BASELINE_GROUPS]
    if args.only:
        cand = [g for g in args.only.split(",") if g]

    t0 = time.time()
    base, y = oof(BASELINE_GROUPS, train, test)
    base_acc = {s: float(accuracy_score(y, base[s] > 0.5)) for s in SEEDS}
    print(f"baseline catboost 3 seeds: {[round(v, 5) for v in base_acc.values()]} "
          f"({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for g in cand:
        t1 = time.time()
        o, _ = oof(BASELINE_GROUPS + [g], train, test)
        deltas = []
        for seed in SEEDS:
            for _, vai in make_folds(y, seed):
                a = float(((o[seed][vai] > 0.5) == y[vai]).mean())
                b = float(((base[seed][vai] > 0.5) == y[vai]).mean())
                deltas.append(a - b)
        d = np.array(deltas)
        r = nb(d, n_tr, n_te)
        acc = {s: float(accuracy_score(y, o[s] > 0.5)) for s in SEEDS}
        mean_acc = float(np.mean(list(acc.values())))
        if r["mean"] >= mde and r["ci95"][0] > 0:
            v = "entra"
        elif r["mean"] < 0:
            v = "sai"
        else:
            v = "inconclusivo"
        rows.append({"group": g, "cv_mean": round(mean_acc, 5),
                     "delta": round(r["mean"], 5),
                     "ci_low": round(r["ci95"][0], 5), "ci_high": round(r["ci95"][1], 5),
                     "p": round(r["p_value"], 4), "verdict": v,
                     "secs": round(time.time() - t1, 1)})
        print(f"{g:16s} cv {mean_acc:.5f} delta {r['mean']:+.5f} "
              f"IC95 [{r['ci95'][0]:+.5f},{r['ci95'][1]:+.5f}] p {r['p_value']:.3f} -> {v} "
              f"({rows[-1]['secs']}s)", flush=True)
        OUT.write_text(json.dumps({"design": {"seeds": SEEDS, "folds": 5, "mde": mde,
                                              "model": "catboost 600/0.05/6/3.0",
                                              "baseline_acc": base_acc},
                                   "rows": rows}, indent=2, ensure_ascii=False) + "\n")

    print(f"\ntotal {time.time() - t0:.0f}s | escritos {len(rows)} grupos em {OUT}")


if __name__ == "__main__":
    main()
