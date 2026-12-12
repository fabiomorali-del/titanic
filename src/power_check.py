"""Poder estatistico do desenho de validacao (licao 16/17).

Por que existe: os 24 grupos de features foram julgados com teste ingenuo por
linha. Reamostragem de CV tem treinos sobrepostos, entao o SE ingenuo e
otimista. Este script calcula o MDE (efeito minimo detectavel) do desenho nas
duas visoes e a curva de poder, para que nenhum experimento futuro seja lido
com regua errada.

Entradas: reports/ablation.csv (deltas e ICs pareados de 3 seeds x 5 folds).
Saida: reports/power_check.json + tabela no stdout.

Formulas:
  MDE80          = (z_{1-alpha/2} + z_{0.80}) * SE      (~2.802 * SE, alpha=0.05)
  Nadeau-Bengio  SE^2 = (1/(k*r) + n_te/n_tr) * sigma^2
  poder(delta)   = Phi(delta/SE - z_crit) + Phi(-delta/SE - z_crit)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
ABLATION = ROOT / "reports" / "ablation.csv"
OUT = ROOT / "reports" / "power_check.json"

ALPHA = 0.05
POWER_TARGET = 0.80
K_FOLDS = 5
R_SEEDS = 3
Z_CRIT = float(norm.ppf(1 - ALPHA / 2))
Z_POW = float(norm.ppf(POWER_TARGET))
MDE_FACTOR = Z_CRIT + Z_POW  # 2.802


def n_train_test() -> tuple[int, int]:
    """Tamanhos reais do split do desenho (train cheio / dobra de validacao)."""
    train = pd.read_csv(ROOT / "data" / "shared" / "train.csv")
    n_tr_full = len(train)
    n_te = math.ceil(n_tr_full / K_FOLDS)
    n_tr = n_tr_full - n_te
    return n_tr, n_te


def nb_inflation(n_tr: int, n_te: int, k: int = K_FOLDS, r: int = R_SEEDS) -> float:
    """Fator de inflacao do SE (Nadeau & Bengio, 2003).

    SE_corrigido / SE_ingenuo = sqrt( (1/(k*r) + n_te/n_tr) / (1/(k*r)) ).
    """
    naive_var = 1.0 / (k * r)
    corrected_var = naive_var + n_te / n_tr
    return math.sqrt(corrected_var / naive_var)


def power_at(delta: float, se: float) -> float:
    """Poder bilateral de detectar |delta| com SE dado (aproximacao normal)."""
    if se <= 0:
        return float("nan")
    return float(norm.cdf(delta / se - Z_CRIT) + norm.cdf(-delta / se - Z_CRIT))


def units_needed(delta: float, se_mean: float, n_units: int) -> int:
    """Unidades pareadas (dobras) para detectar delta com poder 80%.

    `se_mean` e o SE da media de `n_units` dobras independentes; o desvio de
    UMA dobra e se_mean * sqrt(n_units). O SE da media de n unidades e
    se_mean * sqrt(n_units) / sqrt(n) -> n = (MDE_FACTOR * sd_unit / delta)^2.
    """
    if delta <= 0:
        return -1
    sd_unit = se_mean * math.sqrt(n_units)
    return int(math.ceil((MDE_FACTOR * sd_unit / delta) ** 2))


def main() -> None:
    n_tr, n_te = n_train_test()
    df = pd.read_csv(ABLATION)
    tested = df[df["feature"] != "base"].copy()
    n_null = len(tested)

    # SE ingenuo derivado do IC95 pareado ja registrado: (hi - lo) / (2*1.96)
    tested["se_naive"] = (tested["ci95_high"] - tested["ci95_low"]) / (2 * 1.96)
    se_med = float(tested["se_naive"].median())

    infl_r1 = nb_inflation(n_tr, n_te, r=1)
    infl_r3 = nb_inflation(n_tr, n_te, r=R_SEEDS)

    se_nb1 = se_med * infl_r1
    se_nb3 = se_med * infl_r3

    # Maximo esperado de n_null nulos: estatistica de ordem de |N(0,1)|
    z_max_50 = float(norm.ppf(0.5 ** (1 / n_null)))
    z_max_80 = float(norm.ppf(0.80 ** (1 / n_null)))

    grid = [0.001, 0.002, 0.003, 0.004, 0.005, 0.0075, 0.010, 0.015]
    curve = {
        "delta": grid,
        "poder_naive": [round(power_at(d, se_med), 4) for d in grid],
        "poder_nb_r1": [round(power_at(d, se_nb1), 4) for d in grid],
        "poder_nb_r3": [round(power_at(d, se_nb3), 4) for d in grid],
    }

    out = {
        "design": {"k_folds": K_FOLDS, "r_seeds": R_SEEDS, "n_train": n_tr, "n_valid": n_te},
        "se_naive_median": round(se_med, 6),
        "se_naive_range": [round(float(tested["se_naive"].min()), 6),
                           round(float(tested["se_naive"].max()), 6)],
        "nadeau_bengio": {
            "inflation_r1": round(infl_r1, 4),
            "inflation_r3": round(infl_r3, 4),
            "se_corrected_r1": round(se_nb1, 6),
            "se_corrected_r3": round(se_nb3, 6),
        },
        "mde80": {
            "naive": round(MDE_FACTOR * se_med, 6),
            "corrected_r1": round(MDE_FACTOR * se_nb1, 6),
            "corrected_r3": round(MDE_FACTOR * se_nb3, 6),
        },
        "null_max_expected": {
            "n_nulls": n_null,
            "quantile_50": {k: round(z * se_med * infl, 6)
                            for k, z, infl in [("naive", z_max_50, 1.0),
                                               ("nb_r1", z_max_50, infl_r1),
                                               ("nb_r3", z_max_50, infl_r3)]},
            "quantile_80": {k: round(z * se_med * infl, 6)
                            for k, z, infl in [("naive", z_max_80, 1.0),
                                               ("nb_r1", z_max_80, infl_r1),
                                               ("nb_r3", z_max_80, infl_r3)]},
        },
        "largest_observed_delta": round(float(tested["delta"].max()), 6),
        "units_for_mde_0002": units_needed(0.002, se_med, K_FOLDS * R_SEEDS),
        "units_for_mde_0005": units_needed(0.005, se_med, K_FOLDS * R_SEEDS),
        "power_curve": curve,
        "notes": [
            "SE ingenuo derivado dos ICs registrados em ablation.csv (nao remedido).",
            "MDE80 = 2.802 * SE, alpha=0.05 bilateral.",
            "Nadeau-Bengio: SE_corr^2 = (1/(k*r) + n_te/n_tr) * sigma^2.",
            "Unidades pareadas = dobras; 5 folds x N seeds.",
        ],
    }

    # Asserts de sanidade: o que o relatorio afirma tem que ser verdade aqui.
    assert n_tr > n_te > 0
    assert infl_r1 > 1.0 and infl_r3 > infl_r1
    assert out["mde80"]["corrected_r1"] > out["mde80"]["naive"]
    assert out["largest_observed_delta"] < out["null_max_expected"]["quantile_50"]["nb_r1"]
    assert 30 <= out["units_for_mde_0002"] <= 60, "unidades p/ MDE 0.002 fora da faixa esperada"
    assert out["units_for_mde_0005"] < out["units_for_mde_0002"]

    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")

    print(f"desenho: {K_FOLDS} folds x {R_SEEDS} seeds | n_train {n_tr} | n_valid {n_te}")
    print(f"SE ingenuo mediano {se_med:.5f} (min {out['se_naive_range'][0]:.5f}, "
          f"max {out['se_naive_range'][1]:.5f})")
    print(f"inflacao Nadeau-Bengio: x{infl_r1:.2f} (r=1) | x{infl_r3:.2f} (r={R_SEEDS})")
    print(f"MDE80: ingenuo {out['mde80']['naive']:.5f} | "
          f"corrigido r=1 {out['mde80']['corrected_r1']:.5f} | "
          f"corrigido r={R_SEEDS} {out['mde80']['corrected_r3']:.5f}")
    print(f"maximo esperado de {n_null} nulos (50%): "
          f"{out['null_max_expected']['quantile_50']['nb_r1']:.5f} (nb r=1)")
    print(f"maior delta observado: {out['largest_observed_delta']:+.5f}")
    print(f"unidades pareadas p/ MDE 0.002: {out['units_for_mde_0002']} "
          f"(~{math.ceil(out['units_for_mde_0002']/K_FOLDS)} seeds)")
    print("poder vs delta:")
    for d, p1, p2, p3 in zip(curve["delta"], curve["poder_naive"],
                             curve["poder_nb_r1"], curve["poder_nb_r3"]):
        print(f"  {d:.4f} -> naive {p1:.2f} | nb_r1 {p2:.2f} | nb_r3 {p3:.2f}")
    print(f"escrito: {OUT}")


if __name__ == "__main__":
    main()
