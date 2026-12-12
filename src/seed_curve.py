"""Curva de retorno da media de seeds (eixo V da pesquisa 2026-12-12).

Mecanismo: a media de probabilidades entre seeds reduz a variancia
seed-especifica do modelo. `stack_probe` mediu +0.00353 para 5 seeds contra 1.
A pergunta aqui e quanto disso sobra ao passar de 5 para 9/15 — e se vale o
custo, ja que o ganho observado de 1->5 nao prova nada sobre 5->15 (retorno
decrescente, com piso na variancia compartilhada).

Desenho: OOF independente por seed (5 folds pareados), depois media das
probabilidades das primeiras S seeds. Comparacao primaria pre-registrada:
S=15 contra S=5, por dobra, corrigida por Nadeau-Bengio, contra o MDE.

Uso: .venv/bin/python src/seed_curve.py [--seeds 15]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy import stats
from sklearn.metrics import accuracy_score

from cv import make_folds
from features import BASELINE_GROUPS, build_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
REPORT = ROOT / "reports" / "seed_curve.json"
POOL = [42, 7, 2024, 1, 2, 3, 5, 11, 13, 17, 19, 23, 29, 31, 37]
PARAMS = dict(iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
              verbose=0, allow_writing_files=False)


def nb_paired(deltas: np.ndarray, n_tr: int, n_te: int) -> dict:
    n = len(deltas)
    se = float(math.sqrt(deltas.var(ddof=1) * (1.0 / n + n_te / n_tr)))
    t = float(deltas.mean() / se) if se > 0 else 0.0
    return {"mean": float(deltas.mean()), "se_corrected": se,
            "p_value": float(2 * stats.t.sf(abs(t), df=n - 1)),
            "ci95_corrected": [float(deltas.mean() - 1.96 * se),
                               float(deltas.mean() + 1.96 * se)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=15)
    args = ap.parse_args()
    seeds = POOL[: args.seeds]

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    X = fs.X_train.copy()
    for c in X.columns:
        if str(X[c].dtype) == "category":
            X[c] = X[c].astype(object).where(X[c].notna(), "nan").astype(str)
    X.columns = [str(c) for c in X.columns]
    cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    y = fs.y
    n_tr, n_te = len(train) - len(train) // 5, len(train) // 5

    oof = {}
    for seed in seeds:
        p = np.full(len(y), np.nan)
        folds = make_folds(y, seed)
        for tri, vai in folds:
            m = CatBoostClassifier(random_seed=seed, **PARAMS)
            m.fit(X.iloc[tri], y[tri], cat_features=cats)
            p[vai] = m.predict_proba(X.iloc[vai])[:, 1]
        oof[seed] = p
        print(f"seed {seed}: acc {accuracy_score(y, p > 0.5):.5f}", flush=True)

    grid = [1, 3, 5, 9, 15]
    curve = {}
    for S in grid:
        if S > len(seeds):
            continue
        q = np.mean([oof[s] for s in seeds[:S]], axis=0)
        curve[S] = round(float(accuracy_score(y, q > 0.5)), 5)

    # primario: 15 contra 5, por dobra (usar folds da seed 7 como grelha comum)
    folds = make_folds(y, seeds[1])
    q5 = np.mean([oof[s] for s in seeds[:5]], axis=0)
    q15 = np.mean([oof[s] for s in seeds], axis=0)
    deltas = []
    for _, vai in folds:
        a = float(((q15[vai] > 0.5) == y[vai]).mean())
        b = float(((q5[vai] > 0.5) == y[vai]).mean())
        deltas.append(a - b)
    d = np.array(deltas)
    tt = nb_paired(d, n_tr, n_te)
    mde = json.loads((ROOT / "reports" / "power_check.json").read_text())["mde80"]["corrected_r1"]
    v = "sai" if tt["mean"] < 0 else ("entra" if tt["ci95_corrected"][0] > 0 and tt["mean"] >= mde else "inconclusivo")
    # correlacao media entre seeds: piso da variancia que a media nao remove
    corr = np.corrcoef([oof[s] for s in seeds])
    tri = corr[np.triu_indices_from(corr, k=1)]
    out = {"probe": "seed_curve", "seeds": seeds, "acc_by_S": {str(k): v_ for k, v_ in curve.items()},
           "paired_15_vs_5": tt, "mde_corrected_r1": mde, "verdict": v,
           "mean_pairwise_corr": float(tri.mean()),
           "acc_per_seed": {str(s): round(float(accuracy_score(y, oof[s] > 0.5)), 5) for s in seeds}}
    REPORT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print("\nacc por S (seeds):", curve)
    print(f"correlacao media entre seeds: {tri.mean():.4f}")
    print(f"pareado 15 vs 5: {tt['mean']:+.5f} IC95corr {tt['ci95_corrected']} p {tt['p_value']:.4f}")
    print(f"MDE80 corrigido {mde:.5f} -> veredito: {v}")
    print(f"escrito: {REPORT}")


if __name__ == "__main__":
    main()
