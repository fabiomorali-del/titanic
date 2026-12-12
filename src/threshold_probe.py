"""O limiar 0.5 e otimo, ou ha ganho em calibrar o corte? Medido, nao suposto.

Hipotese (barata e plausivel): CatBoost nao retorna probabilidade calibrada; se
as OOF nao estiverem centradas em 0.5, cortar em 0.5 perde acuracia e um limiar
ajustado recupera algo de graca (nenhum treino novo).

Dois numeros precisam ser separados:

1. "Melhor limiar global" (escolhido sobre TODAS as OOF) e otimista por
   construcao: o mesmo dado que escolhe t tambem mede. Nao vale como ganho.
2. "Limiar aninhado" e o teste honesto: dentro de cada dobra, escolhe t apenas
   nas linhas de TREINO daquela dobra e aplica nas linhas de VALIDACAO. E o
   delta que decide contra o MDE.

Uso: PYTHONPATH=src .venv/bin/python src/threshold_probe.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from cv import make_folds

ROOT = Path(__file__).resolve().parents[1]
NPZ = ROOT / "reports" / "error_agreement.npz"
OUT = ROOT / "reports" / "threshold_probe.json"
SEEDS = [42, 7, 2024]
GRID = np.arange(0.42, 0.591, 0.005)


def main() -> None:
    z = np.load(NPZ)
    y = pd.read_csv(ROOT / "data" / "shared" / "train.csv").Transported.astype(int).to_numpy()
    mde = json.loads((ROOT / "reports" / "power_check.json").read_text())[
        "mde80"]["corrected_r1"]

    per_seed = {}
    for seed in SEEDS:
        p = z[f"s{seed}_catboost"]
        # numero otimista, so para mostrar o tamanho do engano
        best_global = max(GRID, key=lambda t: accuracy_score(y, p > t))
        acc_global = float(accuracy_score(y, p > best_global))

        tuned, fixed = [], []
        for tri, vai in make_folds(y, seed):
            t = max(GRID, key=lambda t: accuracy_score(y[tri], p[tri] > t))
            tuned.append(accuracy_score(y[vai], p[vai] > t))
            fixed.append(accuracy_score(y[vai], p[vai] > 0.5))

        per_seed[seed] = {
            "acc_at_0_50": round(float(np.mean(fixed)), 5),
            "acc_nested_threshold": round(float(np.mean(tuned)), 5),
            "delta_nested": round(float(np.mean(tuned) - np.mean(fixed)), 5),
            "optimistic_best_t": round(float(best_global), 3),
            "optimistic_acc": round(acc_global, 5),
            "optimism_gap": round(acc_global - float(np.mean(fixed)), 5),
        }
        print(f"seed {seed}: t=0.50 {np.mean(fixed):.5f} | aninhado {np.mean(tuned):.5f} "
              f"| delta {np.mean(tuned) - np.mean(fixed):+.5f} "
              f"| (otimista t={best_global:.3f} daria {acc_global:.5f}: engano de "
              f"{acc_global - np.mean(fixed):+.5f})", flush=True)

    d = np.array([v["delta_nested"] for v in per_seed.values()])
    verdict = "entra" if d.mean() >= mde else ("sai" if d.mean() < 0 else "abaixo_do_mde")
    out = {
        "probe": "decision_threshold_nested_vs_0.5",
        "per_seed": {str(k): v for k, v in per_seed.items()},
        "mean_delta_nested": round(float(d.mean()), 5),
        "mde_corrected_r1": mde,
        "verdict": verdict,
    }
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"\nmedia delta aninhado {d.mean():+.5f} | MDE {mde:.5f} -> {verdict}")
    print(f"escrito: {OUT}")


if __name__ == "__main__":
    main()
