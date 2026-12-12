"""Limiar `tau` escolhido DENTRO do treino de cada dobra (validacao aninhada).

O numero bruto engana. Medido no OOF inteiro:
    tau=0.500 -> 0.81893
    tau=0.510 -> 0.82020   (+0.00127)
Mas esse 0.510 foi escolhido olhando o proprio OOF, entao o ganho esta inflado:
e otimizacao no conjunto de avaliacao.

Este script faz o certo: um loop externo de 5 dobras; em cada uma, um loop
interno de 5 dobras no TREINO escolhe `tau` (maximizando acuracia OOF interna);
o `tau` escolhido e aplicado UMA vez na validacao externa, que o otimizador
nunca viu. O escore final e a acuracia das 5 validacoes externas concatenadas,
comparada com `tau=0.5` nas MESMAS linhas, com teste pareado por dobra externa.

Se o ganho sobreviver, e real. Se sumir, era ruido de selecao.

Uso: .venv/bin/python src/nested_tau.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from features import BASELINE_GROUPS, build_features

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
OUT = ROOT / "reports" / "nested_tau.json"
SEEDS = [42, 7, 2024]
OUTER = 5
INNER = 5
TAU_GRID = np.round(np.arange(0.40, 0.605, 0.005), 3)


def _strcat(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "nan").astype(str)


def fit_proba(X: pd.DataFrame, y: np.ndarray, tri: np.ndarray, seed: int,
              X_pred: pd.DataFrame) -> np.ndarray:
    from catboost import CatBoostClassifier

    cats = [c for c in X.columns if str(X[c].dtype) == "category"]
    Xt, Xp = X.iloc[tri].copy(), X_pred.copy()
    for c in cats:
        Xt[c] = _strcat(Xt[c])
        Xp[c] = _strcat(Xp[c])
    m = CatBoostClassifier(
        iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
        random_seed=seed, verbose=0, allow_writing_files=False,
    )
    m.fit(Xt, y[tri], cat_features=cats)
    return m.predict_proba(Xp)[:, 1]


def best_tau(y: np.ndarray, prob: np.ndarray) -> tuple[float, float]:
    """tau que maximiza acuracia; empate vai para o mais proximo de 0.5."""
    scores = np.array([accuracy_score(y, (prob > t).astype(int)) for t in TAU_GRID])
    top = scores.max()
    cand = TAU_GRID[scores >= top - 1e-12]
    tau = float(cand[np.argmin(np.abs(cand - 0.5))])
    return tau, float(top)


def main() -> int:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    X, y = fs.X_train, fs.y

    payload: dict = {"seeds": SEEDS, "outer": OUTER, "inner": INNER,
                     "tau_grid": [float(t) for t in TAU_GRID], "per_seed": []}

    for seed in SEEDS:
        outer = StratifiedKFold(OUTER, shuffle=True, random_state=seed).split(X, y)
        per_fold = []
        acc_fixed, acc_tuned = [], []

        for k, (tri_o, vai_o) in enumerate(outer):
            Xtr, ytr = X.iloc[tri_o].reset_index(drop=True), y[tri_o]

            # --- loop interno: probabilidade OOF dentro do treino externo ---
            inner = StratifiedKFold(INNER, shuffle=True, random_state=seed + 1)
            p_in = np.zeros(len(ytr))
            for tri_i, vai_i in inner.split(Xtr, ytr):
                p_in[vai_i] = fit_proba(Xtr, ytr, tri_i, seed, Xtr.iloc[vai_i])
            tau, inner_acc = best_tau(ytr, p_in)

            # --- aplica o tau escolhido na validacao externa (nunca vista) ---
            p_out = fit_proba(X, y, tri_o, seed, X.iloc[vai_o])
            a_tuned = accuracy_score(y[vai_o], (p_out > tau).astype(int))
            a_fixed = accuracy_score(y[vai_o], (p_out > 0.5).astype(int))
            acc_tuned.append(float(a_tuned))
            acc_fixed.append(float(a_fixed))
            per_fold.append(dict(fold=k, tau=tau, inner_acc=round(inner_acc, 5),
                                 outer_tuned=round(float(a_tuned), 5),
                                 outer_fixed=round(float(a_fixed), 5),
                                 delta=round(float(a_tuned - a_fixed), 5)))

        d = np.array(acc_tuned) - np.array(acc_fixed)
        from scipy import stats
        if np.allclose(d, 0):
            p_val, ci = 1.0, [0.0, 0.0]
        else:
            se = d.std(ddof=1) / np.sqrt(len(d))
            tcrit = stats.t.ppf(0.975, df=len(d) - 1)
            p_val = float(stats.ttest_rel(acc_tuned, acc_fixed).pvalue)
            ci = [float(d.mean() - tcrit * se), float(d.mean() + tcrit * se)]

        row = dict(
            seed=seed, folds=per_fold,
            mean_tuned=round(float(np.mean(acc_tuned)), 5),
            mean_fixed=round(float(np.mean(acc_fixed)), 5),
            delta=round(float(d.mean()), 5),
            ci95=[round(ci[0], 5), round(ci[1], 5)],
            p_value=round(p_val, 4),
            taus_chosen=[f["tau"] for f in per_fold],
        )
        payload["per_seed"].append(row)
        OUT.write_text(json.dumps(payload, indent=1) + "\n")
        print(f"seed {seed}: tau=0.5 -> {row['mean_fixed']:.5f} | "
              f"tau* -> {row['mean_tuned']:.5f} | delta {row['delta']:+.5f} "
              f"CI95 [{ci[0]:+.5f},{ci[1]:+.5f}] p={p_val:.3f} "
              f"| taus {row['taus_chosen']}", flush=True)

    deltas = [r["delta"] for r in payload["per_seed"]]
    mean_delta = float(np.mean(deltas))
    payload["summary"] = dict(
        mean_delta=round(mean_delta, 5),
        deltas_per_seed=[round(x, 5) for x in deltas],
        verdict=(
            "entra" if mean_delta > 0 and all(x > 0 for x in deltas) else "sai"
        ),
        reading=("ganho de tau escolhido fora da amostra; se positivo nas 3 seeds "
                 "e maior que o ruido, vale usar"),
    )
    OUT.write_text(json.dumps(payload, indent=1) + "\n")

    print(f"\n=== AGREGADO ===")
    print(f"delta medio (tau aninhado - tau=0.5): {mean_delta:+.5f}")
    print(f"por seed: {[round(x, 5) for x in deltas]}")
    print(f"veredito: {payload['summary']['verdict']}")
    print(f"escrito: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
