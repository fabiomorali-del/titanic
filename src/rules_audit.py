"""Auditoria das duas regras deterministicas: o modelo ja as acerta?

Regras verificadas no EDA (docs/LICOES.md, itens 10):
  R1: HomePlanet == Mars  & Age < 13            -> 100% transportado (174 casos)
  R2: HomePlanet == Europa & CryoSleep == True  -> 98.9% transportado (911 casos)

Elas cobrem 12.5% do train. A pergunta operacional nao e "a regra e verdadeira"
(ja sabemos que e) e sim: **o modelo ja acerta esses casos?** Se sim, aplicar a
regra como pos-processamento nao muda nada. Se nao, o ganho e medivel e a regra
entra com numero, nao com intuicao.

Medido com OOF (5 folds, seed 42) e contagem 2x2 explicita por subconjunto.
A conferencia `assert` amarra o ganho contado ao delta de (tp+tn) — a licao 28.

Uso: .venv/bin/python src/rules_audit.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from cv import make_folds
from features import BASELINE_GROUPS, build_features

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
OUT = ROOT / "reports" / "rules_audit.json"
SEEDS = [42, 7, 2024]
TAU = 0.5


def _strcat(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "nan").astype(str)


def oof_predict(X: pd.DataFrame, y: np.ndarray, seed: int) -> np.ndarray:
    from catboost import CatBoostClassifier

    cats = [c for c in X.columns if str(X[c].dtype) == "category"]
    Xc = X.copy()
    for c in cats:
        Xc[c] = _strcat(Xc[c])
    oof = np.zeros(len(y))
    for tri, vai in make_folds(y, seed):
        m = CatBoostClassifier(
            iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
            random_seed=seed, verbose=0, allow_writing_files=False,
        )
        m.fit(Xc.iloc[tri], y[tri], cat_features=cats)
        oof[vai] = m.predict_proba(Xc.iloc[vai])[:, 1]
    return oof


def block(y: np.ndarray, prob: np.ndarray, mask: np.ndarray) -> dict:
    pred = (prob > TAU).astype(int)
    yy, pp = y[mask], pred[mask]
    tp = int(((pp == 1) & (yy == 1)).sum())
    fn = int(((pp == 0) & (yy == 1)).sum())
    fp = int(((pp == 1) & (yy == 0)).sum())
    tn = int(((pp == 0) & (yy == 0)).sum())
    return dict(n=int(mask.sum()), tp=tp, fn=fn, fp=fp, tn=tn,
                acc=round(float((tp + tn) / max(len(yy), 1)), 5),
                true_rate=round(float(yy.mean()), 5),
                prob_mean=round(float(prob[mask].mean()), 5))


def main() -> int:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    X, y = fs.X_train, fs.y

    r1 = ((train.HomePlanet == "Mars") & (train.Age < 13)).to_numpy()
    r2 = ((train.HomePlanet == "Europa") & (train.CryoSleep == True)).to_numpy()  # noqa: E712
    both = r1 | r2

    payload: dict = {"seeds": SEEDS, "tau": TAU,
                     "n_r1": int(r1.sum()), "n_r2": int(r2.sum()),
                     "n_union": int(both.sum()), "overlap": int((r1 & r2).sum()),
                     "per_seed": []}

    for seed in SEEDS:
        p = oof_predict(X, y, seed)
        pred = (p > TAU).astype(int)
        forced = pred.copy()
        forced[both] = 1                      # pos-processamento: regra diz True

        row = dict(seed=seed, r1=block(y, p, r1), r2=block(y, p, r2),
                   union=block(y, p, both),
                   acc_global_base=round(float(accuracy_score(y, pred)), 5),
                   acc_global_forced=round(float(accuracy_score(y, forced)), 5))

        # 2x2 explicito so no subconjunto das regras (licao 28)
        changed = (forced != pred)
        t = dict(fn_to_tp=int((changed & (pred == 0) & (y == 1)).sum()),
                 fp_to_tn=int((changed & (pred == 1) & (y == 0)).sum()),
                 tn_to_fp=int((changed & (pred == 0) & (y == 0)).sum()),
                 tp_to_fn=int((changed & (pred == 1) & (y == 1)).sum()))
        row["transitions"] = t
        row["G_net"] = (t["fn_to_tp"] + t["fp_to_tn"]) - (t["tn_to_fp"] + t["tp_to_fn"])
        d_correct = int(round((row["acc_global_forced"] - row["acc_global_base"]) * len(y)))
        assert d_correct == row["G_net"], (d_correct, row["G_net"], t)

        payload["per_seed"].append(row)
        OUT.write_text(json.dumps(payload, indent=1) + "\n")
        print(f"seed {seed}: R1 n={row['r1']['n']} acc={row['r1']['acc']:.4f} "
              f"fn={row['r1']['fn']} | R2 n={row['r2']['n']} acc={row['r2']['acc']:.4f} "
              f"fn={row['r2']['fn']} | uniao acc={row['union']['acc']:.4f} "
              f"| global {row['acc_global_base']:.5f} -> {row['acc_global_forced']:.5f} "
              f"({row['G_net']:+d} acertos)", flush=True)

    d = [r["G_net"] for r in payload["per_seed"]]
    payload["summary"] = dict(
        G_net_per_seed=d,
        mean_global_delta=round(float(np.mean(
            [r["acc_global_forced"] - r["acc_global_base"] for r in payload["per_seed"]])), 5),
        verdict=("entra" if all(x > 0 for x in d) and np.mean(d) >= 1 else "sai"),
        rule="entra se G_net > 0 nas 3 seeds (regra nao pode custar acerto em nenhuma)",
    )
    OUT.write_text(json.dumps(payload, indent=1) + "\n")

    print(f"\n=== AGREGADO ===")
    print(f"acertos ganhos por seed: {d}")
    print(f"delta global medio: {payload['summary']['mean_global_delta']:+.5f}")
    print(f"veredito: {payload['summary']['verdict']}")
    print(f"escrito: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
