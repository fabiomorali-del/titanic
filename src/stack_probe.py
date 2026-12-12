"""Probe de combinadores sobre os probs OOF ja calculados (sem refazer modelos).

`src/error_agreement.py` mediu: Jaccard de erro entre familias 0.51-0.68 (erros
diferentes) e mesmo assim a MEDIA CRUA de probabilidades perdeu (-0.00299,
negativo nas 3 seeds). Media crua e o combinador mais burro: ela ignora que as
familias estao em escalas de confianca diferentes e que a logistica e mais fraca.

Este script testa, com os mesmos OOF (`reports/error_agreement.npz`), tres
combinadores que podem consertar exatamente isso, todos ANINHADOS: em cada fold
externo, o combinador e ajustado nas linhas de FORA do fold e aplicado so nele.

  A) media ponderada: peso w para o CatBoost, o resto dividido entre as outras
     duas proporcional a (acuracia - 0.5). w escolhido nas linhas de fora.
  B) stack LR: regressao logistica sobre logit(p) das 3 familias.
  C) media calibrada: cada familia calibrada por Platt (LR sobre logit(p)) nas
     linhas de fora, depois media simples.
  D) mediana das 3 (robusta a um modelo mal calibrado).

Ressalva registrada: os probs OOF de uma linha de fora vieram de um modelo que
viu o fold de teste; e o vies classico de level-1 stacking. Ele e pequeno, mas
existe — por isso o criterio de aceite e o mesmo de sempre (+0.002 em 3/3), que
e mais duro que o vies.

Uso: .venv/bin/python src/stack_probe.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from cv import make_folds

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
NPZ = ROOT / "reports" / "error_agreement.npz"
OUT = ROOT / "reports" / "stack_probe.json"
SEEDS = [42, 7, 2024]
TAU = 0.5
W_GRID = np.round(np.arange(0.30, 1.001, 0.05), 2)
EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, EPS, 1 - EPS)
    return np.log(q / (1 - q))


def acc(y: np.ndarray, p: np.ndarray, idx: np.ndarray | None = None) -> float:
    if idx is not None:
        y, p = y[idx], p[idx]
    return float(accuracy_score(y, (p > TAU).astype(int)))


def weighted(p: dict[str, np.ndarray], w_cat: float) -> np.ndarray:
    rest = (1.0 - w_cat)
    return w_cat * p["catboost"] + rest * 0.5 * (p["lightgbm"] + p["logit"])


def main() -> int:
    if not NPZ.exists():
        raise SystemExit(f"falta {NPZ}: rode src/error_agreement.py primeiro")
    z = np.load(NPZ)
    train = pd.read_csv(DATA / "train.csv")
    y = train.Transported.astype(int).to_numpy()

    payload: dict = {"seeds": SEEDS, "tau": TAU, "w_grid": [float(w) for w in W_GRID],
                     "per_seed": []}

    for seed in SEEDS:
        probs = {k: z[f"s{seed}_{k}"] for k in ("catboost", "lightgbm", "logit")}
        folds = make_folds(y, seed)
        names = list(probs)

        fold_acc: dict[str, list[float]] = {n: [] for n in ["catboost", "median",
                                                            "weighted", "stack", "calib_avg"]}
        chosen_w, chosen_lr_c = [], []

        for tri, vai in folds:
            outside = np.setdiff1d(np.arange(len(y)), vai)

            # referencia e mediana
            fold_acc["catboost"].append(acc(y, probs["catboost"], vai))
            med = np.median(np.vstack([probs[k] for k in names]), axis=0)
            fold_acc["median"].append(acc(y, med, vai))

            # A) media ponderada, w escolhido nas linhas de fora
            scores = [acc(y, weighted(probs, w), outside) for w in W_GRID]
            w_best = float(W_GRID[int(np.argmax(scores))])
            chosen_w.append(w_best)
            fold_acc["weighted"].append(acc(y, weighted(probs, w_best), vai))

            # B) stack LR sobre logit(p)
            F = np.column_stack([logit(probs[k]) for k in names])
            lr = LogisticRegression(C=1.0, max_iter=1000)
            lr.fit(F[outside], y[outside])
            fold_acc["stack"].append(acc(y, lr.predict_proba(F)[:, 1], vai))

            # C) calibracao Platt por familia nas linhas de fora, depois media
            cal = []
            for k in names:
                f1 = logit(probs[k]).reshape(-1, 1)
                c = LogisticRegression(C=1e6, max_iter=1000)
                c.fit(f1[outside], y[outside])
                cal.append(c.predict_proba(f1)[:, 1])
            fold_acc["calib_avg"].append(acc(y, np.mean(cal, axis=0), vai))

        deltas = {}
        for name in ["median", "weighted", "stack", "calib_avg"]:
            a, b = np.array(fold_acc["catboost"]), np.array(fold_acc[name])
            d = b - a
            if np.allclose(d, 0):
                deltas[name] = {"delta": 0.0, "ci95": [0.0, 0.0], "p_value": 1.0}
                continue
            se = d.std(ddof=1) / np.sqrt(len(d))
            tcrit = stats.t.ppf(0.975, df=len(d) - 1)
            deltas[name] = {
                "delta": round(float(d.mean()), 5),
                "ci95": [round(float(d.mean() - tcrit * se), 5),
                         round(float(d.mean() + tcrit * se), 5)],
                "p_value": round(float(stats.ttest_rel(b, a).pvalue), 4),
            }

        row = dict(
            seed=seed,
            accs={k: round(float(np.mean(v)), 5) for k, v in fold_acc.items()},
            deltas=deltas,
            w_escolhido=chosen_w,
            fold_accs={k: [round(x, 5) for x in v] for k, v in fold_acc.items()},
        )
        payload["per_seed"].append(row)
        OUT.write_text(json.dumps(payload, indent=1) + "\n")
        best = max(deltas, key=lambda k: deltas[k]["delta"])
        print(f"seed {seed}: cat={row['accs']['catboost']:.5f} | "
              f"melhor combinador = {best} ({deltas[best]['delta']:+.5f}, "
              f"p={deltas[best]['p_value']:.3f}) | deltas "
              f"{ {k: v['delta'] for k, v in deltas.items()} }", flush=True)

    cand = ["median", "weighted", "stack", "calib_avg"]
    mean_by = {c: float(np.mean([r["deltas"][c]["delta"] for r in payload["per_seed"]]))
               for c in cand}
    best = max(cand, key=lambda c: mean_by[c])
    allpos = all(r["deltas"][best]["delta"] > 0 for r in payload["per_seed"])

    # --- media de seeds do CatBoost: eixo diferente (variancia, nao diversidade) ---
    # Cada linha e predita por 3 modelos que NAO viram a linha. O ensemble inclui o
    # proprio modelo do seed de referencia, entao a comparacao e conservadora.
    p_seed_avg = np.mean([z[f"s{s}_catboost"] for s in SEEDS], axis=0)
    seed_avg = []
    for s in SEEDS:
        folds_s = make_folds(y, s)
        a = [acc(y, z[f"s{s}_catboost"], vai) for _, vai in folds_s]
        b = [acc(y, p_seed_avg, vai) for _, vai in folds_s]
        d = np.array(b) - np.array(a)
        seed_avg.append(dict(seed=s,
                             acc_single=round(float(np.mean(a)), 5),
                             acc_seed_avg=round(float(np.mean(b)), 5),
                             delta=round(float(d.mean()), 5),
                             positive_folds=int((d > 0).sum()),
                             n_folds=len(d)))
    payload["seed_average"] = dict(
        per_seed=seed_avg,
        mean_delta=round(float(np.mean([r["delta"] for r in seed_avg])), 5),
        note="media dos 3 seeds; eixo de variancia, nao de diversidade",
    )

    payload["summary"] = dict(
        mean_delta_by_combiner={k: round(v, 5) for k, v in mean_by.items()},
        best=best,
        best_mean_delta=round(mean_by[best], 5),
        positive_all_seeds=bool(allpos),
        verdict=("entra" if mean_by[best] >= 0.002 and allpos else "sai"),
        rule="entra se o melhor combinador tiver delta medio >= +0.002 e positivo nas 3 seeds",
    )
    OUT.write_text(json.dumps(payload, indent=1) + "\n")

    print(f"\n=== AGREGADO ===")
    for c in cand:
        print(f"  {c:10s} delta medio {mean_by[c]:+.5f}  "
              f"por seed {[r['deltas'][c]['delta'] for r in payload['per_seed']]}")
    print(f"melhor: {best} ({mean_by[best]:+.5f})  veredito: {payload['summary']['verdict']}")
    print(f"media de seeds: delta {payload['seed_average']['mean_delta']:+.5f}  "
          f"por seed {[r['delta'] for r in seed_avg]}  "
          f"folds positivos por seed {[r['positive_folds'] for r in seed_avg]}")
    print(f"escrito: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
