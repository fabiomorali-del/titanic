"""Acordo de erro entre familias de modelo — a pergunta grande de 2026-12-12.

Pergunta: que fracao do erro OOF (~18.5%) e ruido de rotulo compartilhado por
qualquer modelo, e que fracao e sinal que uma familia diferente captura e o
CatBoost nao?

Por que esta pergunta: 24 grupos de features deram nulo, a celula G deu nulo e
o limiar aninhado perdeu. A alavanca ainda nao medida nao e feature — e
diversidade de modelo. E diversidade so vale se os erros forem DIFERENTES.

Tres familias, MESMOS folds (make_folds), MESMAS features (BASELINE_GROUPS):
  1. CatBoost  — a referencia medida (0.81541 CV, 3 seeds x 5 folds)
  2. LightGBM  — GBDT com outro vies indutivo (leaf-wise, sem ordered boosting)
  3. Logistica — one-hot + splines; fronteira de classe completamente diferente

Metricas por seed:
  - acuracia OOF de cada familia (tau=0.5)
  - Jaccard dos conjuntos de erro: |E_a & E_b| / |E_a | E_b|
  - P(b erra | a erra) = |E_a & E_b| / |E_a|  (taxa de erro compartilhada)
  - acuracia do ORACULO das 3 (se alguma acerta): teto absoluto de qualquer blend
  - delta pareado por dobra do blend (media de probabilidades) contra CatBoost

Criterio PRE-REGISTRADO (escrito antes de ver o numero, reports/brief-*.md):
  - "entra"  se delta do blend >= +0.002 e positivo em 3/3 seeds;
  - "para"   se o Jaccard de erro entre familias for > 0.85 em todas as seeds
             (o erro e o mesmo; nao ha o que colher);
  - entre os dois: "inconclusivo", que nao e ganho.

Uso:
    .venv/bin/python src/error_agreement.py --smoke   # 1 seed, 2 folds, 100 iters
    .venv/bin/python src/error_agreement.py           # completo
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from cv import make_folds
from features import BASELINE_GROUPS, build_features

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
OUT = ROOT / "reports" / "error_agreement.json"
SEEDS = [42, 7, 2024]
TAU = 0.5

CONT = ["Age", "CabNum", "TotalSpend", "log_RoomService", "log_FoodCourt",
        "log_ShoppingMall", "log_Spa", "log_VRDeck"]


def _strcat(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "nan").astype(str)


def oof_catboost(X: pd.DataFrame, y: np.ndarray, folds, seed: int, iters: int) -> np.ndarray:
    from catboost import CatBoostClassifier

    cats = [c for c in X.columns if str(X[c].dtype) == "category"]
    Xc = X.copy()
    for c in cats:
        Xc[c] = _strcat(Xc[c])
    oof = np.zeros(len(y))
    for tri, vai in folds:
        m = CatBoostClassifier(
            iterations=iters, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
            random_seed=seed, verbose=0, allow_writing_files=False,
        )
        m.fit(Xc.iloc[tri], y[tri], cat_features=cats)
        oof[vai] = m.predict_proba(Xc.iloc[vai])[:, 1]
    return oof


def oof_lightgbm(X: pd.DataFrame, y: np.ndarray, folds, seed: int, iters: int) -> np.ndarray:
    import lightgbm as lgb

    Xc = X.copy()
    for c in Xc.columns:
        if str(Xc[c].dtype) == "category":
            Xc[c] = _strcat(Xc[c]).astype("category")
    oof = np.zeros(len(y))
    for tri, vai in folds:
        m = lgb.LGBMClassifier(
            n_estimators=iters, learning_rate=0.05, num_leaves=31,
            min_child_samples=20, subsample=0.9, subsample_freq=1,
            colsample_bytree=0.9, random_state=seed, verbose=-1,
        )
        m.fit(Xc.iloc[tri], y[tri])
        oof[vai] = m.predict_proba(Xc.iloc[vai])[:, 1]
    return oof


def _logit_pipeline(X: pd.DataFrame) -> Pipeline:
    cat_cols = [c for c in X.columns if str(X[c].dtype) == "category"]
    cont_cols = [c for c in CONT if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols and c not in cont_cols]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("cont", Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
            ("sp", SplineTransformer(n_knots=8, degree=3, include_bias=False)),
        ]), cont_cols),
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
        ]), num_cols),
    ])
    return Pipeline([("pre", pre),
                     ("lr", LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs"))])


def oof_logit(X: pd.DataFrame, y: np.ndarray, folds, seed: int) -> np.ndarray:
    oof = np.zeros(len(y))
    for tri, vai in folds:
        m = _logit_pipeline(X)
        m.fit(X.iloc[tri], y[tri])
        oof[vai] = m.predict_proba(X.iloc[vai])[:, 1]
    return oof


def fold_accs(y: np.ndarray, prob: np.ndarray, folds) -> list[float]:
    return [float(accuracy_score(y[vai], (prob[vai] > TAU).astype(int))) for _, vai in folds]


def err_sets(y: np.ndarray, probs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: ((p > TAU).astype(int) != y) for k, p in probs.items()}


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return float((a & b).sum() / union) if union else 0.0


def paired(base: list[float], cand: list[float]) -> dict:
    a, b = np.array(base), np.array(cand)
    d = b - a
    if np.allclose(d, 0):
        return {"delta": 0.0, "ci95": [0.0, 0.0], "p_value": 1.0}
    se = d.std(ddof=1) / np.sqrt(len(d))
    tcrit = stats.t.ppf(0.975, df=len(d) - 1)
    return {
        "delta": round(float(d.mean()), 5),
        "ci95": [round(float(d.mean() - tcrit * se), 5),
                 round(float(d.mean() + tcrit * se), 5)],
        "p_value": round(float(stats.ttest_rel(b, a).pvalue), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    seeds = [42] if args.smoke else SEEDS
    n_folds = 2 if args.smoke else 5
    iters = 100 if args.smoke else 600
    out = OUT.with_name("error_agreement_smoke.json") if args.smoke else OUT

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    X, y = fs.X_train, fs.y

    payload: dict = {"seeds": seeds, "n_folds": n_folds, "tau": TAU,
                     "features": BASELINE_GROUPS,
                     "smoke": bool(args.smoke), "per_seed": []}
    all_probs: dict[int, dict[str, np.ndarray]] = {}

    for seed in seeds:
        folds = make_folds(y, seed, n_folds)
        probs = {
            "catboost": oof_catboost(X, y, folds, seed, iters),
            "lightgbm": oof_lightgbm(X, y, folds, seed, iters),
            "logit": oof_logit(X, y, folds, seed),
        }
        blend3 = np.mean([probs["catboost"], probs["lightgbm"], probs["logit"]], axis=0)
        blend2 = np.mean([probs["catboost"], probs["lightgbm"]], axis=0)
        all_probs[seed] = probs

        accs = {k: round(float(accuracy_score(y, (p > TAU).astype(int))), 5)
                for k, p in probs.items()}
        accs["blend3"] = round(float(accuracy_score(y, (blend3 > TAU).astype(int))), 5)
        accs["blend_cat_lgb"] = round(float(accuracy_score(y, (blend2 > TAU).astype(int))), 5)

        E = err_sets(y, probs)
        names = list(probs)
        jac = {f"{a}|{b}": round(jaccard(E[a], E[b]), 4)
               for i, a in enumerate(names) for b in names[i + 1:]}
        cond = {f"{b}_dado_{a}": round(float((E[a] & E[b]).sum() / max(E[a].sum(), 1)), 4)
                for i, a in enumerate(names) for b in names[i + 1:]}
        oracle = float(np.mean([any((probs[k] > TAU).astype(int)[i] == y[i] for k in names)
                                for i in range(len(y))]))

        fa = {k: fold_accs(y, p, folds) for k, p in probs.items()}
        fa["blend3"] = fold_accs(y, blend3, folds)
        fa["blend_cat_lgb"] = fold_accs(y, blend2, folds)

        row = dict(
            seed=seed,
            accs=accs,
            n_errors={k: int(E[k].sum()) for k in names},
            jaccard=jac,
            cond_error=cond,
            oracle_acc=round(oracle, 5),
            blend3_vs_catboost=paired(fa["catboost"], fa["blend3"]),
            blend2_vs_catboost=paired(fa["catboost"], fa["blend_cat_lgb"]),
        )
        payload["per_seed"].append(row)
        out.write_text(json.dumps(payload, indent=1) + "\n")
        print(f"seed {seed}: acc cat={accs['catboost']:.5f} lgb={accs['lightgbm']:.5f} "
              f"logit={accs['logit']:.5f} | blend3={accs['blend3']:.5f} "
              f"(delta {row['blend3_vs_catboost']['delta']:+.5f}) | "
              f"oraculo={oracle:.5f}", flush=True)
        print(f"  jaccard de erro: {jac}", flush=True)
        print(f"  erro compartilhado: {cond}", flush=True)

    d3 = [r["blend3_vs_catboost"]["delta"] for r in payload["per_seed"]]
    max_jac = max(max(r["jaccard"].values()) for r in payload["per_seed"])
    min_jac = min(min(r["jaccard"].values()) for r in payload["per_seed"])
    mean_d3 = float(np.mean(d3))
    # "sai" = o blend perdeu nas 3 seeds. Nao e o mesmo que "inconclusivo":
    # inconclusivo e delta entre 0 e +0.002, que nao paga o criterio.
    if mean_d3 >= 0.002 and all(d > 0 for d in d3):
        verdict = "entra"
    elif all(d <= 0 for d in d3):
        verdict = "sai"
    elif min_jac > 0.85:
        verdict = "para"
    else:
        verdict = "inconclusivo"

    payload["summary"] = dict(
        mean_delta_blend3=round(mean_d3, 5),
        deltas_blend3=[round(x, 5) for x in d3],
        jaccard_min=round(min_jac, 4),
        jaccard_max=round(max_jac, 4),
        oracle_acc_mean=round(float(np.mean([r["oracle_acc"] for r in payload["per_seed"]])), 5),
        verdict=verdict,
        rule="entra se delta>=+0.002 nas 3 seeds; sai se <=0 nas 3; para se "
             "jaccard>0.85 em todas (erro identico); resto = inconclusivo",
        reading=("jaccard baixo com delta negativo significa: os erros sao diferentes, "
                 "mas o modelo fraco nao acerta os erros do forte o bastante para pagar "
                 "o que ele estraga. Media crua de probabilidade e o combinador mais burro; "
                 "calibracao/stack e um teste separado (src/stack_probe.py)."),
    )
    out.write_text(json.dumps(payload, indent=1) + "\n")

    # cache dos probs OOF para os probes de combinador nao refazerem os modelos
    np.savez_compressed(out.with_suffix(".npz"),
                        **{f"s{seed}_{k}": v for seed, d in all_probs.items()
                           for k, v in d.items()})

    print(f"\n=== AGREGADO ===")
    print(f"delta blend3 - catboost: media {mean_d3:+.5f}  por seed {d3}")
    print(f"jaccard de erro: min {min_jac:.4f}  max {max_jac:.4f}")
    print(f"veredito: {verdict}")
    print(f"escrito: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
