"""TabPFN como familia ortogonal ao CatBoost (eixo D da pesquisa 2026-12-12).

Mecanismo testado: TabPFN e uma rede "prior-fitted" treinada em milhoes de
datasets tabulares sinteticos; nao faz particao recursiva, logo nao herda o vies
de fronteira em escada nem a variancia de folha pequena do GBDT. Se esse vies for
o que limita o CatBoost aqui, o TabPFN erra em linhas diferentes (Jaccard baixo)
E o blend paga. Se for "mais do mesmo", Jaccard alto e delta ~0.

Regra do repo: o que decide e o delta pareado na mesma amostra contra o MDE do
desenho (reports/power_check.json), nao o Jaccard nem o numero absoluto.

Uso:
    .venv/bin/python src/tabpfn_probe.py --smoke     # 1 seed, 1 dobra
    .venv/bin/python src/tabpfn_probe.py             # 3 seeds x 5 folds
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score

# tabpfn 10.3 importa is_pandas_df, removido no sklearn 1.10 instalado aqui.
import sklearn.utils._dataframe as _skdf
if not hasattr(_skdf, "is_pandas_df"):
    _skdf.is_pandas_df = lambda X: isinstance(X, pd.DataFrame)

from catboost import CatBoostClassifier  # noqa: E402
from tabpfn import TabPFNClassifier  # noqa: E402

from cv import make_folds  # noqa: E402
from features import BASELINE_GROUPS, build_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
REPORT = ROOT / "reports" / "tabpfn_probe.json"
SEEDS = [42, 7, 2024]

CATBOOST_PARAMS = dict(
    iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
    verbose=0, allow_writing_files=False,
)


def _prep(fs) -> tuple[pd.DataFrame, pd.DataFrame, list[int]]:
    """Codifica categorias como inteiros e devolve seus indices para o TabPFN."""
    Xtr, Xte = fs.X_train.copy(), fs.X_test.copy()
    cat_idx = []
    for j, col in enumerate(Xtr.columns):
        if str(Xtr[col].dtype) == "category" or Xtr[col].dtype == object:
            cats = pd.Index(sorted(set(Xtr[col].dropna().astype(str)) |
                                   set(Xte[col].dropna().astype(str))))
            mapping = {c: i for i, c in enumerate(cats)}
            Xtr[col] = Xtr[col].astype(str).map(mapping)
            Xte[col] = Xte[col].astype(str).map(mapping)
            cat_idx.append(j)
        else:
            Xtr[col] = pd.to_numeric(Xtr[col], errors="coerce")
            Xte[col] = pd.to_numeric(Xte[col], errors="coerce")
    return Xtr, Xte, cat_idx


def _catboost(seed: int):
    return CatBoostClassifier(random_seed=seed, **CATBOOST_PARAMS)


def _tabpfn(seed: int, cat_idx: list[int]):
    return TabPFNClassifier(device="cuda", random_state=seed,
                            categorical_features_indices=cat_idx,
                            show_progress_bar=False)


def run_oof(fs, cat_idx, seeds, max_folds, factory, label: str) -> dict:
    Xtr = fs.Xtr
    y = fs.y
    oof = {}
    for seed in seeds:
        prob = np.full(len(y), np.nan)
        folds = make_folds(y, seed)
        for i, (tri, vai) in enumerate(folds):
            if i >= max_folds:
                break
            m = factory(seed, cat_idx) if label == "tabpfn" else factory(seed)
            if label == "tabpfn":
                m.fit(Xtr.iloc[tri], y[tri])
            else:
                m.fit(Xtr.iloc[tri], y[tri])
            prob[vai] = m.predict_proba(Xtr.iloc[vai])[:, 1]
        oof[seed] = prob
        mask = ~np.isnan(prob)
        print(f"  {label} seed {seed}: acc {accuracy_score(y[mask], prob[mask] > 0.5):.5f} "
              f"({mask.sum()} linhas)")
    return oof


def jaccard_errors(p: np.ndarray, q: np.ndarray, y: np.ndarray) -> float:
    ea = (p > 0.5) != y
    eb = (q > 0.5) != y
    union = (ea | eb).sum()
    return float((ea & eb).sum() / union) if union else 1.0


def nb_paired(deltas: np.ndarray, n_tr: int, n_te: int, k: int = 5) -> dict:
    """t corrigido por Nadeau-Bengio sobre as diferencas por dobra."""
    n = len(deltas)
    se_naive = float(deltas.std(ddof=1) / math.sqrt(n))
    se_corr = float(math.sqrt(deltas.var(ddof=1) * (1.0 / n + n_te / n_tr)))
    t = float(deltas.mean() / se_corr) if se_corr > 0 else 0.0
    p = float(2 * stats.t.sf(abs(t), df=n - 1))
    return {
        "mean": float(deltas.mean()),
        "se_naive": se_naive,
        "se_corrected": se_corr,
        "t": t,
        "p_value": p,
        "ci95_corrected": [float(deltas.mean() - 1.96 * se_corr),
                           float(deltas.mean() + 1.96 * se_corr)],
    }


def verdict(delta_mean: float, ci_low: float, mde: float) -> str:
    if delta_mean < 0:
        return "sai"
    if delta_mean >= 0.002 and ci_low > 0:
        return "entra"
    if delta_mean >= mde:
        return "entra" if ci_low > 0 else "inconclusivo"
    return "inconclusivo"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seeds = SEEDS[:1] if args.smoke else SEEDS
    max_folds = 1 if args.smoke else 5

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    Xtr, Xte, cat_idx = _prep(fs)
    fs.Xtr = Xtr
    n_tr, n_te = len(train) - len(train) // 5, len(train) // 5

    print(f"features: {Xtr.shape[1]} colunas ({len(cat_idx)} categoricas) | "
          f"seeds {seeds} | dobras {max_folds}")
    print("rodando catboost (referencia)...")
    oof_cat = run_oof(fs, cat_idx, seeds, max_folds, _catboost, "catboost")
    print("rodando tabpfn...")
    oof_tab = run_oof(fs, cat_idx, seeds, max_folds, _tabpfn, "tabpfn")

    y = fs.y
    per_seed = {}
    for seed in seeds:
        p, q = oof_cat[seed], oof_tab[seed]
        mask = ~np.isnan(p) & ~np.isnan(q)
        acc_c = float(accuracy_score(y[mask], p[mask] > 0.5))
        acc_t = float(accuracy_score(y[mask], q[mask] > 0.5))
        ea, eb = (p[mask] > 0.5) != y[mask], (q[mask] > 0.5) != y[mask]
        oracle = float(1 - (ea & eb).sum() / mask.sum())
        blended = (p[mask] + q[mask]) / 2
        acc_b = float(accuracy_score(y[mask], blended > 0.5))
        per_seed[seed] = {
            "n": int(mask.sum()),
            "acc_catboost": round(acc_c, 5),
            "acc_tabpfn": round(acc_t, 5),
            "delta_tabpfn": round(acc_t - acc_c, 5),
            "delta_blend": round(acc_b - acc_c, 5),
            "jaccard_errors": round(jaccard_errors(p[mask], q[mask], y[mask]), 4),
            "oracle_pair": round(oracle, 5),
        }

    deltas = np.array([per_seed[s]["delta_tabpfn"] for s in seeds])
    deltas_b = np.array([per_seed[s]["delta_blend"] for s in seeds])
    test_ = nb_paired(deltas, n_tr, n_te) if len(deltas) > 1 else {
        "mean": float(deltas[0]), "se_corrected": float("nan"),
        "p_value": float("nan"), "ci95_corrected": [float("nan")] * 2}
    test_b = nb_paired(deltas_b, n_tr, n_te) if len(deltas_b) > 1 else {
        "mean": float(deltas_b[0]), "se_corrected": float("nan"),
        "p_value": float("nan"), "ci95_corrected": [float("nan")] * 2}

    mde = json.loads((ROOT / "reports" / "power_check.json").read_text())["mde80"]["corrected_r1"]
    out = {
        "probe": "tabpfn_vs_catboost",
        "design": {"seeds": seeds, "folds": max_folds, "n": len(y),
                   "features": BASELINE_GROUPS, "n_features": int(Xtr.shape[1])},
        "per_seed": {str(k): v for k, v in per_seed.items()},
        "paired_tabpfn": test_,
        "paired_blend": test_b,
        "mde_corrected_r1": mde,
        "verdict_tabpfn": verdict(test_["mean"], test_["ci95_corrected"][0], mde),
        "verdict_blend": verdict(test_b["mean"], test_b["ci95_corrected"][0], mde),
    }
    REPORT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")

    print("\nresultado por seed:")
    for s, v in per_seed.items():
        print(f"  seed {s}: cat {v['acc_catboost']:.5f} | tab {v['acc_tabpfn']:.5f} "
              f"| delta {v['delta_tabpfn']:+.5f} | blend {v['delta_blend']:+.5f} "
              f"| Jaccard {v['jaccard_errors']:.3f} | oraculo {v['oracle_pair']:.5f}")
    print(f"\npareado tabpfn: delta {test_['mean']:+.5f} "
          f"IC95corr {test_['ci95_corrected']} p {test_['p_value']:.4f}")
    print(f"pareado blend : delta {test_b['mean']:+.5f} "
          f"IC95corr {test_b['ci95_corrected']} p {test_b['p_value']:.4f}")
    print(f"MDE80 corrigido {mde:.5f}")
    print(f"veredito tabpfn: {out['verdict_tabpfn']} | blend: {out['verdict_blend']}")
    print(f"escrito: {REPORT}")


if __name__ == "__main__":
    main()
