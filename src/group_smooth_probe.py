"""Suavizacao intra-grupo das probabilidades (eixo S da pesquisa 2026-12-12).

Mecanismo medido, nao suposto: `noise_probe` mostrou que dois passageiros do
mesmo grupo concordam no alvo +5.4pp acima do que a independencia preveria. Se o
modelo ignora parte dessa coerencia (ele ve CabinCount e Pos, mas nao GroupSize
nem o grupo como unidade), entao puxar cada probabilidade na direcao da media do
seu grupo deve reduzir erro — sem nenhuma informacao de alvo.

p'_i = (1 - lam) * p_i + lam * mean_{j in grupo(i)} p_j

O grupo vem do PassengerId (gggg_pp), disponivel no teste. A media e calculada
sobre TODAS as linhas preditas de uma vez, que e exatamente a condicao do teste
(todas as linhas do teste sao previstas juntas).

Pre-registro: lam = 0.5 (metade do caminho) e o teste primario; a grade de lam e
diagnostico, nao criterio. Decisao: delta pareado por dobra contra o MDE.

Uso:
    .venv/bin/python src/group_smooth_probe.py --smoke
    .venv/bin/python src/group_smooth_probe.py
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
REPORT = ROOT / "reports" / "group_smooth_probe.json"
SEEDS = [42, 7, 2024]
LAM_PRIMARY = 0.5
PARAMS = dict(iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
              verbose=0, allow_writing_files=False)


def smooth(p: np.ndarray, groups: np.ndarray, lam: float) -> np.ndarray:
    s = pd.Series(p).groupby(groups).transform("mean").to_numpy()
    return (1 - lam) * p + lam * s


def nb_paired(deltas: np.ndarray, n_tr: int, n_te: int) -> dict:
    n = len(deltas)
    se = float(math.sqrt(deltas.var(ddof=1) * (1.0 / n + n_te / n_tr)))
    t = float(deltas.mean() / se) if se > 0 else 0.0
    return {"mean": float(deltas.mean()), "se_corrected": se, "t": t,
            "p_value": float(2 * stats.t.sf(abs(t), df=n - 1)),
            "ci95_corrected": [float(deltas.mean() - 1.96 * se),
                               float(deltas.mean() + 1.96 * se)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seeds = SEEDS[:1] if args.smoke else SEEDS

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    X = fs.X_train.copy()
    for c in X.columns:
        if str(X[c].dtype) == "category":
            X[c] = X[c].astype(object).where(X[c].notna(), "nan").astype(str)
    X.columns = [str(c) for c in X.columns]
    # pandas 3 reporta astype(object) como dtype 'str', nao object: usar o teste
    # semantico em vez de comparar dtype.
    cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    y = fs.y
    g = train.PassengerId.str.split("_").str[0].to_numpy()
    n_tr, n_te = len(train) - len(train) // 5, len(train) // 5

    grid = [0.0, 0.15, 0.3, 0.5, 0.7, 1.0]
    per_seed, deltas = {}, []
    for seed in seeds:
        p = np.full(len(y), np.nan)
        folds = make_folds(y, seed)
        for tri, vai in folds:
            m = CatBoostClassifier(random_seed=seed, **PARAMS)
            m.fit(X.iloc[tri], y[tri], cat_features=cats)
            p[vai] = m.predict_proba(X.iloc[vai])[:, 1]
        accs = {}
        for lam in grid:
            q = smooth(p, g, lam)
            accs[lam] = float(accuracy_score(y, q > 0.5))
            if lam == LAM_PRIMARY:
                for vai in (v for _, v in folds):
                    base = float(((p[vai] > 0.5) == y[vai]).mean())
                    sm = float(((q[vai] > 0.5) == y[vai]).mean())
                    deltas.append(sm - base)
        per_seed[seed] = {f"{k:.2f}": round(v, 5) for k, v in accs.items()}
        print(f"seed {seed}: " + " | ".join(f"lam {k:.2f} {v:.5f}" for k, v in accs.items()))

    d = np.array(deltas)
    tt = nb_paired(d, n_tr, n_te)
    assert abs(tt["mean"] - np.mean([per_seed[s][f"{LAM_PRIMARY:.2f}"] - per_seed[s]["0.00"]
                                     for s in seeds])) < 1e-4, "delta por dobra != por seed"
    mde = json.loads((ROOT / "reports" / "power_check.json").read_text())["mde80"]["corrected_r1"]
    v = "sai" if tt["mean"] < 0 else ("entra" if tt["ci95_corrected"][0] > 0 and tt["mean"] >= mde else "inconclusivo")
    out = {"probe": "group_smooth", "design": {"seeds": seeds, "lam_primary": LAM_PRIMARY,
                                               "features": BASELINE_GROUPS, "units": int(len(d))},
           "grid_acc": {str(k): v_ for k, v_ in per_seed.items()},
           "paired_lam_primary": tt, "mde_corrected_r1": mde, "verdict": v}
    REPORT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"\npareado lam={LAM_PRIMARY}: {tt['mean']:+.5f} IC95corr {tt['ci95_corrected']} "
          f"p {tt['p_value']:.4f}")
    print(f"MDE80 corrigido {mde:.5f} -> veredito: {v}")
    print(f"escrito: {REPORT}")


if __name__ == "__main__":
    main()
