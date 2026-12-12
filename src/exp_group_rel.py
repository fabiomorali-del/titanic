"""Features de grupo RELATIVAS (proposta IAS/P3): saem do que ja existe no dado.

Diferente de GROUP_SIZE/SOLO/POS (ja ablatados e nulos), estas comparam o
individuo contra o proprio grupo:
  - GRP_SPEND_SHARE : gasto pessoal / gasto total do grupo (dependente com
                      gasto zero cuja familia gasta = assinatura distinta)
  - GRP_AGE_DIFF    : Age - mediana de Age do grupo
  - GRP_YOUNGEST    : e a crianca do grupo?
  - GRP_HAS_CHILD   : o grupo tem alguma crianca (Age<13)?
  - GRP_AGE_SPREAD  : max-min de Age no grupo (multigeracional)
  - CABIN_OCC       : ocupacao da cabine a que pertence (distinta de GroupSize:
                      um grupo pode ocupar varias cabines e uma cabine pode
                      ter gente de grupos diferentes)

Teste: CatBoost, 3 seeds x 5 folds, t pareado contra o bateria base (0.81541).

Uso: .venv/bin/python src/exp_group_rel.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from cv import CVResult, make_folds, paired_test
from features import BASELINE_GROUPS, FEATURE_GROUPS, build_features

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
OUT = ROOT / "reports" / "exp_group_rel.json"
SEEDS = [42, 7, 2024]
NEW_GROUPS = ["GRP_SPEND_SHARE", "GRP_AGE", "CABIN_OCC"]


def _to_str_cat(s: pd.Series) -> pd.Series:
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
    payload: dict = {"model": "catboost", "seeds": SEEDS, "configs": {}}
    base = run(BASELINE_GROUPS, "base")
    payload["configs"]["base"] = dict(cv_mean=round(base.mean, 5), cv_std=round(base.std, 5))
    print(f"base                 {base.mean:.5f} +/- {base.std:.5f}", flush=True)
    OUT.write_text(json.dumps(payload, indent=1) + "\n")

    for g in NEW_GROUPS:
        r = run(BASELINE_GROUPS + [g], f"base+{g}")
        t = paired_test(base, r)
        verdict = "entra" if t["sig"] and t["delta"] > 0 else "sai"
        payload["configs"][f"base+{g}"] = dict(
            cv_mean=round(r.mean, 5), cv_std=round(r.std, 5),
            delta=round(t["delta"], 5),
            ci95=[round(t["ci95"][0], 5), round(t["ci95"][1], 5)],
            p_value=round(t["p_value"], 4), verdict=verdict,
        )
        OUT.write_text(json.dumps(payload, indent=1) + "\n")
        print(
            f"base+{g:16s} {r.mean:.5f} +/- {r.std:.5f}  delta={t['delta']:+.5f} "
            f"IC95=[{t['ci95'][0]:+.5f},{t['ci95'][1]:+.5f}] p={t['p_value']:.3f} -> {verdict}",
            flush=True,
        )

    all_new = BASELINE_GROUPS + NEW_GROUPS
    r = run(all_new, "base+ALL_GROUP_REL")
    t = paired_test(base, r)
    verdict = "entra" if t["sig"] and t["delta"] > 0 else "sai"
    payload["configs"]["base+ALL_GROUP_REL"] = dict(
        cv_mean=round(r.mean, 5), cv_std=round(r.std, 5), delta=round(t["delta"], 5),
        ci95=[round(t["ci95"][0], 5), round(t["ci95"][1], 5)],
        p_value=round(t["p_value"], 4), verdict=verdict,
    )
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(
        f"{'base+ALL_GROUP_REL':21s} {r.mean:.5f} +/- {r.std:.5f}  delta={t['delta']:+.5f} "
        f"IC95=[{t['ci95'][0]:+.5f},{t['ci95'][1]:+.5f}] p={t['p_value']:.3f} -> {verdict}",
        flush=True,
    )
    print(f"\nescrito: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
