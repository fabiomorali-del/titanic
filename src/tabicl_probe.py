"""TabICL como familia ortogonal ao CatBoost (eixo D, versao destravada).

Por que TabICL e nao TabPFN: os pesos do TabPFN 10.3 estao atras de aceite de
licenca + token da Prior Labs (bloqueio de conta, nao tecnico). TabICLv2
(INRIA, ICML 2025) e open source, baixa o checkpoint sozinho, e no TabArena tem
ELO acima do CatBoost tunado (1565 vs 1394, pagina "State of Tabular Foundation
Models", set/2026). Mesma familia indutora: rede pre-treinada em tabelas
sinteticas com in-context learning, sem particao recursiva — logo, vies de erro
diferente do GBDT.

Hipotese: se o limite aqui e o vies de fronteira em escada do GBDT, o TabICL
erra em linhas diferentes e o blend paga. Se for "mais do mesmo", Jaccard alto e
delta ~0.

Decisao: delta pareado POR DOBRA (15 unidades em 3 seeds x 5 folds), corrigido
por Nadeau-Bengio, contra o MDE do desenho. Jaccard e oraculo sao diagnostico,
nao criterio.

Uso:
    .venv/bin/python src/tabicl_probe.py --smoke   # 1 seed, 1 dobra
    .venv/bin/python src/tabicl_probe.py           # 3 seeds x 5 folds
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy import stats
from sklearn.metrics import accuracy_score
from tabicl import TabICLClassifier

from cv import make_folds
from features import BASELINE_GROUPS, build_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
REPORT = ROOT / "reports" / "tabicl_probe.json"
SEEDS = [42, 7, 2024]
CATBOOST_PARAMS = dict(iterations=600, learning_rate=0.05, depth=6,
                       l2_leaf_reg=3.0, verbose=0, allow_writing_files=False)


def prep(fs) -> tuple[pd.DataFrame, list[int]]:
    """Categorias -> inteiros (TabICL aceita, mas inteiro e o caminho estavel)."""
    X = fs.X_train.copy()
    cat_idx = []
    for j, col in enumerate(X.columns):
        if str(X[col].dtype) == "category" or X[col].dtype == object:
            X[col] = X[col].astype("category").cat.codes.astype(float)
            X[col] = X[col].replace(-1, np.nan)
            cat_idx.append(j)
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce")
    return X, cat_idx


def nb_paired(deltas: np.ndarray, n_tr: int, n_te: int) -> dict:
    n = len(deltas)
    se_naive = float(deltas.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    se_corr = float(math.sqrt(deltas.var(ddof=1) * (1.0 / n + n_te / n_tr))) if n > 1 else float("nan")
    t = float(deltas.mean() / se_corr) if se_corr and se_corr > 0 else 0.0
    return {"mean": float(deltas.mean()), "se_naive": se_naive,
            "se_corrected": se_corr, "t": t,
            "p_value": float(2 * stats.t.sf(abs(t), df=n - 1)) if n > 1 else float("nan"),
            "ci95_corrected": [float(deltas.mean() - 1.96 * se_corr),
                               float(deltas.mean() + 1.96 * se_corr)] if n > 1 else [float("nan")] * 2}


def verdict(mean: float, ci_low: float, mde: float) -> str:
    if mean < 0:
        return "sai"
    if ci_low > 0 and mean >= mde:
        return "entra"
    return "inconclusivo"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--estimators", type=int, default=8)
    args = ap.parse_args()
    seeds = SEEDS[:1] if args.smoke else SEEDS
    max_folds = 1 if args.smoke else 5

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    X, cat_idx = prep(fs)
    y = fs.y
    n_tr, n_te = len(train) - len(train) // 5, len(train) // 5
    print(f"features {X.shape} | categoricas {len(cat_idx)} | seeds {seeds} | dobras {max_folds}")

    per_seed, d_tab, d_blend = {}, [], []
    for seed in seeds:
        p_cat = np.full(len(y), np.nan)
        p_tab = np.full(len(y), np.nan)
        folds = make_folds(y, seed)
        t0 = time.time()
        for i, (tri, vai) in enumerate(folds):
            if i >= max_folds:
                break
            m = CatBoostClassifier(random_seed=seed, **CATBOOST_PARAMS)
            m.fit(X.iloc[tri], y[tri])
            p_cat[vai] = m.predict_proba(X.iloc[vai])[:, 1]

            k = TabICLClassifier(n_estimators=args.estimators, device="cuda",
                                 random_state=seed, verbose=False)
            k.fit(X.iloc[tri], y[tri])
            p_tab[vai] = k.predict_proba(X.iloc[vai])[:, 1]

            ya = y[vai]
            d_tab.append(float(((p_tab[vai] > 0.5) == ya).mean() - ((p_cat[vai] > 0.5) == ya).mean()))
            blend = (p_cat[vai] + p_tab[vai]) / 2
            d_blend.append(float(((blend > 0.5) == ya).mean() - ((p_cat[vai] > 0.5) == ya).mean()))

        mask = ~np.isnan(p_cat) & ~np.isnan(p_tab)
        acc_c = float(accuracy_score(y[mask], p_cat[mask] > 0.5))
        acc_t = float(accuracy_score(y[mask], p_tab[mask] > 0.5))
        acc_b = float(accuracy_score(y[mask], ((p_cat[mask] + p_tab[mask]) / 2) > 0.5))
        ea, eb = (p_cat[mask] > 0.5) != y[mask], (p_tab[mask] > 0.5) != y[mask]
        union = (ea | eb).sum()
        per_seed[seed] = {"n": int(mask.sum()), "acc_catboost": round(acc_c, 5),
                          "acc_tabicl": round(acc_t, 5), "acc_blend": round(acc_b, 5),
                          "jaccard_errors": round(float((ea & eb).sum() / union), 4) if union else 1.0,
                          "oracle_pair": round(float(1 - (ea & eb).sum() / mask.sum()), 5),
                          "secs": round(time.time() - t0, 1)}
        print(f"seed {seed}: cat {acc_c:.5f} | tabicl {acc_t:.5f} | blend {acc_b:.5f} "
              f"| Jaccard {per_seed[seed]['jaccard_errors']:.3f} "
              f"| oraculo {per_seed[seed]['oracle_pair']:.5f} ({per_seed[seed]['secs']}s)")

    a, b = np.array(d_tab), np.array(d_blend)
    tt, tb = nb_paired(a, n_tr, n_te), nb_paired(b, n_tr, n_te)
    # invariante: media por dobra == media dos deltas por seed
    assert abs(tt["mean"] - np.mean([per_seed[s]["acc_tabicl"] - per_seed[s]["acc_catboost"]
                                     for s in seeds])) < 1e-4, "delta por dobra != delta por seed"
    mde = json.loads((ROOT / "reports" / "power_check.json").read_text())["mde80"]["corrected_r1"]
    out = {
        "probe": "tabicl_vs_catboost",
        "design": {"seeds": seeds, "folds": max_folds, "n": int(len(y)),
                   "features": BASELINE_GROUPS, "n_features": int(X.shape[1]),
                   "tabicl_n_estimators": args.estimators, "units": int(len(a))},
        "per_seed": {str(k): v for k, v in per_seed.items()},
        "paired_tabicl": tt, "paired_blend": tb, "mde_corrected_r1": mde,
        "verdict_tabicl": verdict(tt["mean"], tt["ci95_corrected"][0], mde),
        "verdict_blend": verdict(tb["mean"], tb["ci95_corrected"][0], mde),
    }
    REPORT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"\npareado tabicl (n={len(a)}): {tt['mean']:+.5f} IC95corr {tt['ci95_corrected']} "
          f"p {tt['p_value']:.4f}")
    print(f"pareado blend  (n={len(b)}): {tb['mean']:+.5f} IC95corr {tb['ci95_corrected']} "
          f"p {tb['p_value']:.4f}")
    print(f"MDE80 corrigido {mde:.5f} -> tabicl: {out['verdict_tabicl']} | blend: {out['verdict_blend']}")
    print(f"escrito: {REPORT}")


if __name__ == "__main__":
    main()
