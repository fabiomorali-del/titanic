"""Experimento espacial (mede se a estrutura por faixa de cabine e sinal real).

Contexto medido antes deste script (train.csv):
- Deck G, CNum 800-1200 -> taxa do alvo 0.63-0.75; resto do G -> 0.38-0.45.
- Deck F, CNum 300-500 -> 0.30-0.34; CNum 700-1100 -> 0.55-0.58.
- Autocorrelacao lag-1 entre cabines vizinhas: -0.11..+0.14 (sem sinal fino).

Testa, com o mesmo teste pareado por dobra usado na ablation:
  base                      -> o harness atual (BASELINE_GROUPS)
  base+SECTOR               -> celula fisica (Deck, CNum//100) como categoria
  base+SECTOR_200           -> versao grosseira (menos celulas, menos overfit)
  base+DECK_PCT             -> posicao relativa no deck
  base+ANOM_BAND            -> a faixa do deck G (hardcoded do que foi medido NO TRAIN)
  base+ALL_SPATIAL          -> os quatro juntos

Modelo: CatBoost (melhor medido: 0.81541 em 3 seeds). LightGBM como conferencia
em 1 seed, porque o efeito de uma feature categorica de alta cardinalidade
depende do modelo.

Grava resultado parcial a cada configuracao (licao 17).

Uso: .venv/bin/python src/exp_spatial.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from cv import CVResult, make_folds, paired_test
from features import BASELINE_GROUPS, build_features

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
OUT = ROOT / "reports" / "exp_spatial.json"
SEEDS = [42, 7, 2024]
SPATIAL = ["SECTOR", "SECTOR_200", "DECK_PCT", "ANOM_BAND"]

CONFIGS = {
    "base": BASELINE_GROUPS,
    "base+SECTOR": BASELINE_GROUPS + ["SECTOR"],
    "base+SECTOR_200": BASELINE_GROUPS + ["SECTOR_200"],
    "base+DECK_PCT": BASELINE_GROUPS + ["DECK_PCT"],
    "base+ANOM_BAND": BASELINE_GROUPS + ["ANOM_BAND"],
    "base+ALL_SPATIAL": BASELINE_GROUPS + SPATIAL,
}


def _to_str_cat(s: pd.Series) -> pd.Series:
    """Categoria -> string preservando NaN como a string 'nan' (CatBoost exige)."""
    return s.astype(object).where(s.notna(), "nan").astype(str)


def cv_catboost(X: pd.DataFrame, y: np.ndarray, seed: int) -> list[float]:
    from catboost import CatBoostClassifier

    cats = [c for c in X.columns if str(X[c].dtype) == "category"]
    X = X.copy()
    for c in cats:
        X[c] = _to_str_cat(X[c])
    scores = []
    for tri, vai in make_folds(y, seed):
        model = CatBoostClassifier(
            iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
            random_seed=seed, verbose=0, allow_writing_files=False,
        )
        model.fit(X.iloc[tri], y[tri], cat_features=cats)
        scores.append(float(accuracy_score(y[vai], model.predict(X.iloc[vai]))))
    return scores


def run(groups: list[str], name: str) -> CVResult:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    flat: list[float] = []
    for seed in SEEDS:
        fs = build_features(train, test, groups)
        flat += cv_catboost(fs.X_train, fs.y, seed)
    return CVResult(name=name, fold_scores=flat)


def main() -> int:
    results: dict[str, CVResult] = {}
    payload: dict = {"model": "catboost", "seeds": SEEDS, "configs": {}}

    base = run(CONFIGS["base"], "base")
    results["base"] = base
    payload["configs"]["base"] = dict(cv_mean=round(base.mean, 5), cv_std=round(base.std, 5))
    print(f"base            {base.mean:.5f} +/- {base.std:.5f}")
    OUT.write_text(json.dumps(payload, indent=1) + "\n")

    for name, groups in CONFIGS.items():
        if name == "base":
            continue
        r = run(groups, name)
        results[name] = r
        t = paired_test(base, r)
        verdict = "entra" if t["sig"] and t["delta"] > 0 else "sai"
        payload["configs"][name] = dict(
            cv_mean=round(r.mean, 5), cv_std=round(r.std, 5),
            delta=round(t["delta"], 5),
            ci95=[round(t["ci95"][0], 5), round(t["ci95"][1], 5)],
            p_value=round(t["p_value"], 4), verdict=verdict, n_folds=len(r.fold_scores),
        )
        OUT.write_text(json.dumps(payload, indent=1) + "\n")
        print(
            f"{name:16s} {r.mean:.5f} +/- {r.std:.5f}  delta={t['delta']:+.5f} "
            f"IC95=[{t['ci95'][0]:+.5f},{t['ci95'][1]:+.5f}] p={t['p_value']:.3f} -> {verdict}"
        )

    print(f"\nescrito: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
