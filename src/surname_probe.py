"""Sobrenome como identidade familiar (eixo I da pesquisa 2026-12-12).

Hipotese: familias compartilham destino acima do que cabine/grupo explicam.
O grupo SURNAME ja testado no repo mede apenas o TAMANHO da familia; aqui entra
a IDENTIDADE (string), que o CatBoost converte em estatistica de alvo ordenada
calculada DENTRO da dobra de treino — logo, sem vazamento.

Teste: pareado nas mesmas dobras, CatBoost congelado (600/0.05/6/3.0), 3 seeds x
5 folds. Decide o delta corrigido por Nadeau-Bengio contra o MDE do desenho.

Uso: .venv/bin/python src/surname_probe.py [--smoke]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy import stats
from sklearn.metrics import accuracy_score

from cv import make_folds
from features import BASELINE_GROUPS, build_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
OUT = ROOT / "reports" / "surname_probe.json"
SEEDS = [42, 7, 2024]
PARAMS = dict(iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
              verbose=0, allow_writing_files=False)


def surname(df: pd.DataFrame) -> pd.Series:
    """Ultimo token do nome; '__NA__' quando ausente."""
    s = df["Name"].fillna("__NA__").astype(str).str.strip().str.split().str[-1]
    return s.replace("", "__NA__").fillna("__NA__")


def oof_acc(X: pd.DataFrame, y: np.ndarray, cats: list[str], seed: int,
            folds: list[tuple]) -> tuple[np.ndarray, float]:
    prob = np.full(len(y), np.nan)
    for tri, vai in folds:
        m = CatBoostClassifier(random_seed=seed, **PARAMS)
        m.fit(X.iloc[tri], y[tri], cat_features=cats)
        prob[vai] = m.predict_proba(X.iloc[vai])[:, 1]
    return prob, float(accuracy_score(y, prob > 0.5))


def nb(deltas: np.ndarray, n_tr: int, n_te: int) -> dict:
    n = len(deltas)
    se = math.sqrt(deltas.var(ddof=1) * (1.0 / n + n_te / n_tr))
    t = float(deltas.mean() / se) if se > 0 else 0.0
    return {"mean": float(deltas.mean()), "se_corrected": se,
            "p_value": float(2 * stats.t.sf(abs(t), df=n - 1)),
            "ci95_corrected": [float(deltas.mean() - 1.96 * se),
                               float(deltas.mean() + 1.96 * se)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seeds = SEEDS[:1] if args.smoke else SEEDS

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    X0 = fs.X_train.copy()
    cats0 = [c for c in X0.columns if str(X0[c].dtype) == "category"]
    # pandas 3 preserva pd.NA em astype(str); CatBoost rejeita NaN categorico.
    for c in cats0:
        X0[c] = X0[c].astype(object).where(X0[c].notna(), "nan").astype(str)

    X1 = X0.copy()
    X1["SurnameId"] = surname(train).astype(str)
    cats1 = cats0 + ["SurnameId"]

    n_sur = X1["SurnameId"].nunique()
    n_tr, n_te = len(train) - len(train) // 5, len(train) // 5
    mde = json.loads((ROOT / "reports" / "power_check.json").read_text())["mde80"]["corrected_r1"]

    per_seed, deltas = {}, []
    for seed in seeds:
        folds = make_folds(fs.y, seed)
        p0, a0 = oof_acc(X0, fs.y, cats0, seed, folds)
        p1, a1 = oof_acc(X1, fs.y, cats1, seed, folds)
        per_seed[seed] = {"acc_base": round(a0, 5), "acc_surname": round(a1, 5),
                          "delta": round(a1 - a0, 5)}
        for (_, vai) in folds:
            a = float(((p1[vai] > 0.5) == fs.y[vai]).mean())
            b = float(((p0[vai] > 0.5) == fs.y[vai]).mean())
            deltas.append(a - b)
        print(f"seed {seed}: base {a0:.5f} | surname {a1:.5f} | delta {a1 - a0:+.5f}")

    deltas = np.array(deltas)
    test_ = nb(deltas, n_tr, n_te)
    # Invariante: media das dobras == media dos deltas por seed (senao o
    # calculo por dobra nao esta medindo acuracia).
    assert abs(test_["mean"] - np.mean([v["delta"] for v in per_seed.values()])) < 1e-6, \
        "delta por dobra nao bate com delta por seed"
    if test_["mean"] < 0:
        verdict = "sai"
    elif test_["ci95_corrected"][0] > 0 and test_["mean"] >= 0.002:
        verdict = "entra"
    else:
        verdict = "inconclusivo"
    out = {
        "probe": "surname_identity",
        "design": {"seeds": seeds, "folds": 5, "n_surnames": int(n_sur),
                   "model": "catboost 600/0.05/6/3.0", "features": BASELINE_GROUPS},
        "per_seed": {str(k): v for k, v in per_seed.items()},
        "paired": test_,
        "mde_corrected_r1": mde,
        "verdict": verdict,
    }
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"\npareado: {test_['mean']:+.5f} IC95corr {test_['ci95_corrected']} "
          f"p {test_['p_value']:.4f}")
    print(f"MDE80 corrigido {mde:.5f} -> veredito: {verdict}")
    print(f"escrito: {OUT}")


if __name__ == "__main__":
    main()
