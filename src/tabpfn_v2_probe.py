"""Eixo TabPFN v2.2 (prior antigo) -- nunca rodado neste projeto.

Por que este eixo e' diferente de tudo que ja' medimos:
  - O TabPFN v3.5 que usamos exige fine-tune em GPU grande; local ele da' OOM
    (LICOES #193) e so' rodou no Colab. O v2.2 e' um modelo *diferente*: outro
    prior de pre-treino, outra arquitetura, roda zero-shot em 6 GB de VRAM.
  - Se o vies do v3.5 FT e' "mais do mesmo" em relacao ao GBDT, o v2.2 pode
    errar em linhas diferentes -- e ai' paga como membro do stack.

Desenho (identico ao bundle para o delta ser comparavel):
  - folds group-disjoint congelados do bundle: /tmp/sn/folds/folds_s{42,123,2026}.csv
  - features = BASELINE_GROUPS (16 colunas), categorias como inteiros
  - TabPFN v2.2 zero-shot, n_estimators=8, device=cuda
  - 3 seeds x 5 folds -> OOF por seed + media das 3

Perguntas respondidas:
  1. TabPFN v2.2 sozinho bate o stack4 (0.831128 s42) / a media do bundle (0.828045)?
  2. Como 5o membro do stacker, adiciona acima do MDE 0.005119?
  3. Jaccard de erro vs stack4 -- se alto, e' "mais do mesmo".

Uso: /tmp/tv/bin/python src/tabpfn_v2_probe.py
Saida: reports/tabpfn_v2_probe.json, reports/tabpfn_v2_oof.npy, reports/tabpfn_v2_test.npy
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import BASELINE_GROUPS, build_features  # noqa: E402

OUT = ROOT / "reports" / "tabpfn_v2_probe.json"
BUNDLE = Path("/tmp/sn")
SEEDS = [42, 123, 2026]
MEMBERS = ["tp35_frozen", "tp35_ft", "tp35_ftrefit", "tp35_ft_long_ne2"]
MDE = 0.005119


def encode(fs):
    Xtr, Xte = fs.X_train.copy(), fs.X_test.copy()
    cat_idx = []
    for j, col in enumerate(Xtr.columns):
        if str(Xtr[col].dtype) in ("category", "object", "string"):
            cats = pd.Index(sorted(set(Xtr[col].dropna().astype(str)) |
                                   set(Xte[col].dropna().astype(str))))
            mp = {c: i for i, c in enumerate(cats)}
            Xtr[col] = Xtr[col].astype(str).map(mp).astype("float64")
            Xte[col] = Xte[col].astype(str).map(mp).astype("float64")
            cat_idx.append(j)
        else:
            Xtr[col] = pd.to_numeric(Xtr[col], errors="coerce").astype("float64")
            Xte[col] = pd.to_numeric(Xte[col], errors="coerce").astype("float64")
    return Xtr.to_numpy(), Xte.to_numpy(), cat_idx


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def nested_stack(Z, folds, y):
    pred = np.full(len(y), np.nan)
    for k in range(1, 6):
        f, h = folds != k, folds == k
        s = LogisticRegression(C=1, max_iter=2000).fit(Z[f], y[f])
        pred[h] = s.predict_proba(Z[h])[:, 1]
    return pred


def main():
    from tabpfn import TabPFNClassifier

    tr = pd.read_csv(ROOT / "data/shared/train.csv")
    te = pd.read_csv(ROOT / "data/shared/test.csv")
    fs = build_features(tr, te, groups=BASELINE_GROUPS)
    Xtr, Xte, cat_idx = encode(fs)
    y = fs.y
    print(f"X={Xtr.shape} cats={len(cat_idx)}", flush=True)

    res = {"probe": "tabpfn_v2.2_zero_shot", "n_features": Xtr.shape[1],
           "cat_idx": cat_idx, "n_estimators": 8, "mde": MDE, "per_seed": {}}
    oofs, tests, t0 = {}, [], time.time()

    for seed in SEEDS:
        folds = pd.read_csv(BUNDLE / "folds" / f"folds_s{seed}.csv").fold.to_numpy()
        pred = np.full(len(y), np.nan)
        test_parts = []
        for k in range(1, 6):
            fit, hold = folds != k, folds == k
            clf = TabPFNClassifier(device="cuda", n_estimators=8,
                                   categorical_features_indices=cat_idx,
                                   random_state=seed, )
            clf.fit(Xtr[fit], y[fit])
            pred[hold] = clf.predict_proba(Xtr[hold])[:, 1]
            test_parts.append(clf.predict_proba(Xte)[:, 1])
        acc = float(accuracy_score(y, pred >= .5))
        oofs[seed] = pred
        tests.append(np.mean(test_parts, axis=0))

        # stack4 (membros publicos) nas MESMAS folds, para delta pareado
        Z4 = np.column_stack([logit(pd.read_csv(BUNDLE / "members" / m / f"s{seed}_oof.csv").p.to_numpy())
                              for m in MEMBERS])
        p4 = nested_stack(Z4, folds, y)
        acc4 = float(accuracy_score(y, p4 >= .5))

        # stack5 = stack4 + TabPFN v2.2
        Z5 = np.column_stack([Z4, logit(pred)])
        p5 = nested_stack(Z5, folds, y)
        acc5 = float(accuracy_score(y, p5 >= .5))

        e_v2, e_4 = (pred >= .5) != y, (p4 >= .5) != y
        jac = float((e_v2 & e_4).sum() / max((e_v2 | e_4).sum(), 1))
        res["per_seed"][str(seed)] = {
            "acc_tabpfn_v2": round(acc, 6),
            "acc_stack4_same_folds": round(acc4, 6),
            "acc_stack5_v2": round(acc5, 6),
            "delta_stack5_vs_stack4": round(acc5 - acc4, 6),
            "jaccard_err_v2_vs_stack4": round(jac, 4),
            "secs": round(time.time() - t0, 1),
        }
        print(json.dumps(res["per_seed"][str(seed)]), flush=True)

    ps = res["per_seed"]
    d5 = np.array([ps[str(s)]["delta_stack5_vs_stack4"] for s in SEEDS])
    a2 = np.array([ps[str(s)]["acc_tabpfn_v2"] for s in SEEDS])
    a4 = np.array([ps[str(s)]["acc_stack4_same_folds"] for s in SEEDS])
    avg_oof = np.mean([oofs[s] for s in SEEDS], axis=0)
    res["summary"] = {
        "acc_tabpfn_v2_mean": round(float(a2.mean()), 6),
        "acc_stack4_mean_same_folds": round(float(a4.mean()), 6),
        "delta_v2_vs_stack4": round(float(a2.mean() - a4.mean()), 6),
        "delta_stack5_mean": round(float(d5.mean()), 6),
        "stack5_positive_seeds": int((d5 > 0).sum()),
        "beats_mde": bool(d5.mean() >= MDE),
        "acc_3seed_avg_oof": round(float(accuracy_score(y, avg_oof >= .5)), 6),
        "reference_stack4_s42": 0.831128,
        "reference_bundle_stack4_5seed_mean": 0.828045,
        "seconds": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(res, indent=2))
    np.save(ROOT / "reports/tabpfn_v2_oof.npy", avg_oof)
    np.save(ROOT / "reports/tabpfn_v2_test.npy", np.mean(tests, axis=0))
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()
