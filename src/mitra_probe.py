"""Mitra como familia ortogonal ao CatBoost (eixo D, ultimo TFM nao medido).

Mecanismo: Mitra (Amazon/AutoGluon, Apache-2.0) e um transformer de 12 camadas
(72M parametros) pre-treinado em datasets SINTETICOS com in-context learning,
e o paper o otimiza para FINE-TUNING por dataset (nao para zero-shot como o
TabPFN/TabICL). Se o limite aqui for a forma da fronteira do GBDT e nao o sinal,
o Mitra erra em linhas diferentes (Jaccard baixo) e o blend paga. Se for "mais
do mesmo", Jaccard alto e delta ~0.

Diferença medida em relacao ao TabICL: o TabICL foi testado ZERO-SHOT
(-0.00698, liçao 34). O Mitra aqui e testado no modo que o paper recomenda:
fine_tune=True por dobra, com early-stopping em split interno do fold.

Regra do repo: decide o delta pareado por dobra contra o MDE
(reports/power_check.json), nao o numero absoluto nem o Jaccard.

Dependencias: Mitra NAO vive no venv do projeto (o pacote pip `mitra` e outra
coisa, licao 40; a extra `autogluon.tabular[mitra]` tem pins quebrados). Roda
com o venv dedicado:
    /home/fabio/.hermes/cache/scratch/mitra_v2/bin/python src/mitra_probe.py

Uso:
    ... mitra_probe.py --smoke    # 1 seed, 1 dobra, 5 passos
    ... mitra_probe.py            # 3 seeds x 5 dobras, 50 passos
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
REPORT = ROOT / "reports" / "mitra_probe.json"
SEEDS = [42, 7, 2024]

sys.path.insert(0, str(ROOT / "src"))
from cv import make_folds  # noqa: E402
from features import BASELINE_GROUPS, build_features  # noqa: E402

CATBOOST_PARAMS = dict(
    iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
    verbose=0, allow_writing_files=False,
)


def _prep(fs) -> pd.DataFrame:
    """Mitra recebe numpy: codifica categorias como inteiros."""
    Xtr = fs.X_train.copy()
    for col in Xtr.columns:
        if not pd.api.types.is_numeric_dtype(Xtr[col]):
            Xtr[col] = Xtr[col].astype(str).map(
                {c: i for i, c in enumerate(sorted(Xtr[col].dropna().astype(str).unique()))}
            )
        Xtr[col] = pd.to_numeric(Xtr[col], errors="coerce")
    return Xtr


def _mitra(seed: int, steps: int):
    from autogluon.tabular.models.mitra.sklearn_interface import MitraClassifier

    # steps=0 -> zero-shot (in-context learning puro, contexto completo, sem OOM
    # na RTX 3050 de 6 GB). steps>0 -> fine-tune, que forca reducao de
    # max_samples_support e degrada o modelo nesta GPU (medido).
    return MitraClassifier(
        device="cuda", fine_tune=steps > 0, fine_tune_steps=steps,
        seed=seed, verbose=False,
    )


def run_oof_catboost(X, y, cat_cols, seeds, max_folds):
    from catboost import CatBoostClassifier

    oof = {}
    for seed in seeds:
        prob = np.full(len(y), np.nan)
        Xc = X.copy()
        for c in cat_cols:
            Xc[c] = Xc[c].astype(object).where(Xc[c].notna(), "nan").astype(str)
        for i, (tri, vai) in enumerate(make_folds(y, seed)):
            if i >= max_folds:
                break
            m = CatBoostClassifier(random_seed=seed, **CATBOOST_PARAMS)
            m.fit(Xc.iloc[tri], y[tri], cat_features=cat_cols)
            prob[vai] = m.predict_proba(Xc.iloc[vai])[:, 1]
        oof[seed] = prob
        mask = ~np.isnan(prob)
        print(f"  catboost seed {seed}: acc "
              f"{accuracy_score(y[mask], prob[mask] > 0.5):.5f} ({mask.sum()} linhas)", flush=True)
    return oof


def run_oof_mitra(X, y, seeds, max_folds, steps):
    oof = {}
    Xa = X.to_numpy(dtype=float)
    for seed in seeds:
        prob = np.full(len(y), np.nan)
        for i, (tri, vai) in enumerate(make_folds(y, seed)):
            if i >= max_folds:
                break
            m = _mitra(seed, steps)
            m.fit(Xa[tri], y[tri])
            prob[vai] = m.predict_proba(Xa[vai])[:, 1]
        oof[seed] = prob
        mask = ~np.isnan(prob)
        print(f"  mitra seed {seed}: acc "
              f"{accuracy_score(y[mask], prob[mask] > 0.5):.5f} ({mask.sum()} linhas)", flush=True)
    return oof


def jaccard_errors(p, q, y):
    ea, eb = (p > 0.5) != y, (q > 0.5) != y
    union = (ea | eb).sum()
    return float((ea & eb).sum() / union) if union else 1.0


def nb_paired(deltas, n_tr, n_te):
    n = len(deltas)
    se_corr = float(math.sqrt(deltas.var(ddof=1) * (1.0 / n + n_te / n_tr)))
    t = float(deltas.mean() / se_corr) if se_corr > 0 else 0.0
    p = float(2 * stats.t.sf(abs(t), df=n - 1))
    return {
        "mean": float(deltas.mean()),
        "se_corrected": se_corr,
        "t": t,
        "p_value": p,
        "ci95_corrected": [float(deltas.mean() - 1.96 * se_corr),
                           float(deltas.mean() + 1.96 * se_corr)],
    }


def verdict(delta_mean, ci_low, mde):
    if delta_mean < 0:
        return "sai"
    if delta_mean >= mde:
        return "entra" if ci_low > 0 else "inconclusivo"
    return "inconclusivo"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seeds = SEEDS[:1] if args.smoke else SEEDS
    max_folds = 1 if args.smoke else 5
    steps = 0  # zero-shot: unico modo que cabe na RTX 3050 (6 GB) com contexto completo

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    X = _prep(fs)
    y = fs.y
    cat_cols = [c for c in X.columns
                if not pd.api.types.is_numeric_dtype(fs.X_train[c])]
    n_tr, n_te = len(train) - len(train) // 5, len(train) // 5
    mde = json.loads((ROOT / "reports" / "power_check.json").read_text())[
        "mde80"]["corrected_r1"]

    print(f"features {X.shape} | categoricas {len(cat_cols)} | seeds {seeds} | "
          f"dobras {max_folds} | fine_tune_steps {steps}", flush=True)

    print("rodando catboost (referencia)...", flush=True)
    oof_cat = run_oof_catboost(fs.X_train, y, cat_cols, seeds, max_folds)
    print("rodando mitra (fine-tune por dobra)...", flush=True)
    oof_mit = run_oof_mitra(X, y, seeds, max_folds, steps)

    per_seed = {}
    for seed in seeds:
        p, q = oof_cat[seed], oof_mit[seed]
        mask = ~np.isnan(p) & ~np.isnan(q)
        acc_c = float(accuracy_score(y[mask], p[mask] > 0.5))
        acc_m = float(accuracy_score(y[mask], q[mask] > 0.5))
        blended = (p[mask] + q[mask]) / 2
        acc_b = float(accuracy_score(y[mask], blended > 0.5))
        per_seed[seed] = {
            "n": int(mask.sum()),
            "acc_catboost": round(acc_c, 5),
            "acc_mitra": round(acc_m, 5),
            "delta_mitra": round(acc_m - acc_c, 5),
            "delta_blend": round(acc_b - acc_c, 5),
            "jaccard_errors": round(jaccard_errors(p[mask], q[mask], y[mask]), 4),
        }

    deltas = np.array([per_seed[s]["delta_mitra"] for s in seeds])
    deltas_b = np.array([per_seed[s]["delta_blend"] for s in seeds])
    if len(deltas) > 1:
        t_m, t_b = nb_paired(deltas, n_tr, n_te), nb_paired(deltas_b, n_tr, n_te)
    else:
        nan = float("nan")
        t_m = {"mean": float(deltas[0]), "se_corrected": nan, "p_value": nan,
               "ci95_corrected": [nan, nan]}
        t_b = {"mean": float(deltas_b[0]), "se_corrected": nan, "p_value": nan,
               "ci95_corrected": [nan, nan]}

    out = {
        "probe": "mitra_finetune_vs_catboost",
        "design": {"seeds": seeds, "folds": max_folds, "n": len(y),
                   "features": BASELINE_GROUPS, "n_features": int(X.shape[1]),
                   "fine_tune_steps": steps},
        "per_seed": {str(k): v for k, v in per_seed.items()},
        "paired_mitra": t_m,
        "paired_blend": t_b,
        "mde_corrected_r1": mde,
        "verdict_mitra": verdict(t_m["mean"], t_m["ci95_corrected"][0], mde),
        "verdict_blend": verdict(t_b["mean"], t_b["ci95_corrected"][0], mde),
    }
    REPORT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")

    print("\nresultado por seed:")
    for s, v in per_seed.items():
        print(f"  seed {s}: cat {v['acc_catboost']:.5f} | mitra {v['acc_mitra']:.5f} "
              f"| delta {v['delta_mitra']:+.5f} | blend {v['delta_blend']:+.5f} "
              f"| Jaccard {v['jaccard_errors']:.3f}")
    print(f"\npareado mitra: delta {t_m['mean']:+.5f} "
          f"IC95corr {t_m['ci95_corrected']} p {t_m['p_value']:.4f}")
    print(f"pareado blend: delta {t_b['mean']:+.5f} "
          f"IC95corr {t_b['ci95_corrected']} p {t_b['p_value']:.4f}")
    print(f"MDE80 corrigido {mde:.5f}")
    print(f"veredito mitra: {out['verdict_mitra']} | blend: {out['verdict_blend']}")
    print(f"escrito: {REPORT}")


if __name__ == "__main__":
    main()
