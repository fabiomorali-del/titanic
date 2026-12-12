"""Ablation sistematica com teste pareado (FASE 3).

Para cada grupo de features: mede CV em 3 seeds x 5 folds, sempre nas MESMAS
dobras da base, e aplica t de Student pareado sobre a diferenca por dobra.

Veredito:
  entra  -> delta medio > 0 E IC95 inteiramente acima de zero E p < 0.05
  sai    -> qualquer outra coisa (delta positivo mas dentro do ruido nao entra)

Saida: reports/ablation.csv
"""

from __future__ import annotations

import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from cv import (
    CVResult,
    build_features,
    cross_validate,
    load_datasets,
    paired_test,
)
from features import BASELINE_GROUPS

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "ablation.csv"
SEEDS = [42, 7, 2024]
N_SPLITS = 5

CANDIDATE_GROUPS = [
    "SPEND_SPLIT",
    "NO_SPEND",
    "CABIN_REGION",
    "GROUP_SIZE",
    "SOLO",
    "IMPUTE_GROUP",
    "DECK_SAFE",
    "SURNAME",
    "MISSING_FLAGS",
    # grupos espaciais: a taxa do alvo varia por faixa de cabine (0.30 a 0.75)
    "SECTOR",
    "SECTOR_200",
    "DECK_PCT",
    "ANOM_BAND",
]

# Grupos que ja estao na base e precisam justificar a permanencia.
LOO_GROUPS = [g for g in BASELINE_GROUPS if g != "BASE"]


def evaluate(groups: list[str], train, test, name: str) -> tuple[CVResult, list[CVResult]]:
    per_seed = []
    for seed in SEEDS:
        fs = build_features(train, test, groups)
        per_seed.append(cross_validate(fs, seed=seed, name=f"{name}_s{seed}"))
    flat = [s for r in per_seed for s in r.fold_scores]
    return CVResult(name=name, fold_scores=flat), per_seed


def main() -> int:
    train, test = load_datasets()
    OUT.parent.mkdir(parents=True, exist_ok=True)

    base_agg, base_seeds = evaluate(BASELINE_GROUPS, train, test, "base")
    base_flat = base_agg.fold_scores
    print(f"base: {base_agg.mean:.5f} +/- {base_agg.std:.5f} ({len(base_flat)} dobras, {len(SEEDS)} seeds)")

    rows = [
        dict(
            feature="base",
            cv_mean=round(base_agg.mean, 5),
            cv_std=round(base_agg.std, 5),
            delta=0.0,
            ci95_low=0.0,
            ci95_high=0.0,
            p_value=1.0,
            verdict="base",
            seeds=",".join(map(str, SEEDS)),
            n_folds=len(base_flat),
        )
    ]

    for g in CANDIDATE_GROUPS:
        agg, _ = evaluate(BASELINE_GROUPS + [g], train, test, f"base+{g}")
        test_res = paired_test(
            CVResult("base", base_flat), CVResult(f"base+{g}", agg.fold_scores)
        )
        verdict = "entra" if test_res["sig"] else "sai"
        rows.append(
            dict(
                feature=g,
                cv_mean=round(agg.mean, 5),
                cv_std=round(agg.std, 5),
                delta=round(test_res["delta"], 5),
                ci95_low=round(test_res["ci95"][0], 5),
                ci95_high=round(test_res["ci95"][1], 5),
                p_value=round(test_res["p_value"], 4),
                verdict=verdict,
                seeds=",".join(map(str, SEEDS)),
                n_folds=len(agg.fold_scores),
            )
        )
        print(
            f"{g:14s} {agg.mean:.5f} +/- {agg.std:.5f}  "
            f"delta={test_res['delta']:+.5f} IC95=[{test_res['ci95'][0]:+.5f},{test_res['ci95'][1]:+.5f}] "
            f"p={test_res['p_value']:.3f} -> {verdict}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(f"\nescrito: {OUT}")

    # Leave-one-out: cada grupo da base tem que justificar a permanencia.
    loo_rows = []
    print("\n-- leave-one-out (base sem o grupo) --")
    for g in LOO_GROUPS:
        kept = [x for x in BASELINE_GROUPS if x != g]
        agg, _ = evaluate(kept, train, test, f"base-{g}")
        test_res = paired_test(
            CVResult("base", base_flat), CVResult(f"base-{g}", agg.fold_scores)
        )
        # Se tirar o grupo piora (delta negativo e significativo), o grupo fica.
        keeps = test_res["sig"] and test_res["delta"] < 0
        verdict = "manter" if keeps else ("sai" if test_res["delta"] > 0 else "empata")
        loo_rows.append(
            dict(
                feature=f"-{g}",
                cv_mean=round(agg.mean, 5),
                cv_std=round(agg.std, 5),
                delta=round(test_res["delta"], 5),
                ci95_low=round(test_res["ci95"][0], 5),
                ci95_high=round(test_res["ci95"][1], 5),
                p_value=round(test_res["p_value"], 4),
                verdict=verdict,
                seeds=",".join(map(str, SEEDS)),
                n_folds=len(agg.fold_scores),
            )
        )
        print(
            f"sem {g:12s} {agg.mean:.5f} +/- {agg.std:.5f}  "
            f"delta={test_res['delta']:+.5f} "
            f"IC95=[{test_res['ci95'][0]:+.5f},{test_res['ci95'][1]:+.5f}] "
            f"p={test_res['p_value']:.3f} -> {verdict}"
        )

    df_all = pd.concat([df, pd.DataFrame(loo_rows)], ignore_index=True)
    df_all.to_csv(OUT, index=False)
    print(f"\nescrito final (forward + leave-one-out): {OUT}")
    print(df_all.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
