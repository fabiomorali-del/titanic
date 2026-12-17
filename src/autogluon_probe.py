"""Eixo nunca testado neste projeto: AutoGluon (stacker automatico).

Pergunta honesta: o AutoGluon, com as features do projeto e CV group-disjoint,
bate o stack4 publico (OOF nested 0.831128 / LB 0.82604)?

Desenho:
  - 5 folds group-disjoint congelados (sha256 8b8d8882..., os mesmos do stack4)
  - features = BASELINE_GROUPS + os grupos que a ablation mediu como neutros/positivos
  - AutoGluon TabularPredictor, presets medium_quality, time_limit curto
  - metrica: accuracy OOF nested (fold k predito por modelo treinado nos outros 4)

Saida: reports/autogluon_probe.json
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import build_features  # noqa: E402

OUT = ROOT / "reports" / "autogluon_probe.json"
GROUPS = ["BASE", "SPEND_LOG", "TOTAL", "CABIN_NUM", "CABIN_COUNT", "POS",
          "GROUP_SIZE", "SOLO", "SPEND_SPLIT", "NO_SPEND"]


def main():
    from autogluon.tabular import TabularPredictor

    tr = pd.read_csv(ROOT / "data/shared/train.csv")
    te = pd.read_csv(ROOT / "data/shared/test.csv")
    fs = build_features(tr, te, groups=GROUPS)
    X, Xt, y = fs.X_train.copy(), fs.X_test.copy(), fs.y

    # folds congelados do stack4 publico
    folds = pd.read_csv("/tmp/sn/folds/folds_s42.csv").fold.to_numpy()
    h = hashlib.sha256(",".join(map(str, folds)).encode()).hexdigest()
    assert h == "8b8d8882968f5a1cb2a8d0b68cfbff1f41d82be1ebaff441aff69fcfc41effca", h

    # AutoGluon: converter categorias para string, deixar NaN como NaN
    for c in X.columns:
        if str(X[c].dtype) in ("category", "object", "string"):
            X[c] = X[c].astype("string")
            Xt[c] = Xt[c].astype("string")

    pred = np.full(len(y), np.nan)
    test_parts = []
    fold_acc, t0 = [], time.time()
    for k in range(1, 6):
        fit, hold = folds != k, folds == k
        dtr = X[fit].copy()
        dtr["Transported"] = y[fit]
        p = TabularPredictor(label="Transported", eval_metric="accuracy",
                             path=f"/tmp/ag_fold{k}", verbosity=0)
        p.fit(dtr, presets="medium_quality", time_limit=300,
              num_bag_folds=0, num_stack_levels=0)
        ph = p.predict_proba(X[hold])
        pos = [c for c in ph.columns if str(c) in ("1", "True", 1, True)][0]
        pred[hold] = ph[pos].to_numpy()
        fold_acc.append(float(((pred[hold] >= .5).astype(int) == y[hold]).mean()))
        test_parts.append(p.predict_proba(Xt)[pos].to_numpy())
        print(f"fold {k}: acc={fold_acc[-1]:.6f} ({time.time()-t0:.0f}s)", flush=True)

    acc = float(((pred >= .5).astype(int) == y).mean())
    res = {
        "axis": "AutoGluon (nunca testado neste projeto)",
        "feature_groups": GROUPS,
        "fold_sha256": h,
        "fold_acc": [round(a, 6) for a in fold_acc],
        "oof_acc": round(acc, 6),
        "reference_stack4_public_oof": 0.831128,
        "reference_ours_nest4_oof": 0.829403,
        "delta_vs_stack4": round(acc - 0.831128, 6),
        "delta_vs_ours_nest4": round(acc - 0.829403, 6),
        "mde": 0.005119,
        "beats_mde": bool(acc - 0.831128 >= 0.005119),
        "seconds": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(res, indent=2))
    np.save(ROOT / "reports/autogluon_oof.npy", pred)
    np.save(ROOT / "reports/autogluon_test.npy", np.mean(test_parts, axis=0))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
