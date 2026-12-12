"""Fine-tuning do TabPFN v3.5 por dobra (eixo D aberto - comissao IAS 2026-12-12).

Evidencia externa: o notebook "honesto" (Taeyang) usa TabPFN v3.5 FINE-TUNED em
cada dobra e sobe de 0.82020 (stack congelado) para 0.82604 (LB) com o
fine-tune. Nenhum eixo de feature passa o MDE medido localmente; o unico eixo
aberto com sinal externo e o fine-tuning por dobra, que esta bloqueado no
TABPFN_TOKEN (Prior Labs) do usuario.

Esta ferramenta fica pronta para rodar num comando quando o token existir.
Se TABPFN_TOKEN nao estiver no ambiente, aborta sem gastar compute.

Mecanismo: o fine-tune ajusta os pesos do TabPFN v3.5 no subset da dobra com
early-stopping em um split de validacao dentro do fold (o que e o que torna o
OOF honesto - so ve labels dentro do fold). Receita do notebook honesto:
epochs=30, lr=1e-5, early_stopping_patience=8 (FT_BASE).

Uso:
    export TABPFN_TOKEN=<token do usuario>
    .venv/bin/python src/tabpfn_finetune_probe.py --smoke   # 1 dobra, epochs=2
    .venv/bin/python src/tabpfn_finetune_probe.py           # 3 seeds x 5 dobras
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score
# tabpfn 10.3 importa is_pandas_df, removido no sklearn 1.10.
import sklearn.utils._dataframe as _skdf
if not hasattr(_skdf, "is_pandas_df"):
    _skdf.is_pandas_df = lambda X: isinstance(X, pd.DataFrame)

from catboost import CatBoostClassifier  # noqa: E402
import torch  # noqa: E402
from tabpfn import TabPFNClassifier  # noqa: E402
from tabpfn.constants import ModelVersion  # noqa: E402
from tabpfn.errors import TabPFNCUDAOutOfMemoryError  # noqa: E402
from tabpfn.finetuning import FinetunedTabPFNClassifier  # noqa: E402

from cv import make_folds  # noqa: E402
from features import BASELINE_GROUPS, build_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
REPORT = ROOT / "reports" / "tabpfn_finetune_probe.json"
SEEDS = [42, 7, 2024]

# Receita FT_BASE do notebook honesto. Smoke reduz para epochs=2.
FT_FULL = dict(epochs=30, learning_rate=1e-5, early_stopping=True,
               early_stopping_patience=8, validation_split_ratio=0.2)

CATBOOST_PARAMS = dict(
    iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
    verbose=0, allow_writing_files=False,
)


def _prep(fs) -> tuple[pd.DataFrame, pd.DataFrame, list[int]]:
    """Codifica categorias como inteiros (mesmo prep do tabpfn_probe)."""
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


def _finetune(seed: int, cat_idx: list[int], ft: dict):
    """TabPFN v3.5 fine-tuned: parte do pre-trained e ajusta no subset da dobra.
    O early-stopping usa um split de validacao DENTRO do fold (o que torna o
    OOF honesto - so ve labels do fold).

    n_finetune_ctx_plus_query_samples e o tamanho do meta-dataset por passo.
    O default (50.000) aloca para 50k linhas e estoura 6 GB mesmo com 5.5k de
    treino; 4096 cabe e ainda cobre o fold inteiro varias vezes.
    """
    return FinetunedTabPFNClassifier(
        device="cuda",
        model_version=ModelVersion.V3_5,
        extra_classifier_kwargs={"categorical_features_indices": cat_idx},
        random_state=seed,
        early_stopping=ft["early_stopping"],
        early_stopping_patience=ft["early_stopping_patience"],
        learning_rate=ft["learning_rate"],
        epochs=ft["epochs"],
        validation_split_ratio=ft["validation_split_ratio"],
        n_finetune_ctx_plus_query_samples=ft["meta_dataset"],
        n_estimators_finetune=ft["n_estimators"],
        n_estimators_validation=ft["n_estimators"],
        n_estimators_final_inference=ft["n_estimators"],
    )


def run_oof_ft(Xtr, y, cat_idx, seeds, max_folds, ft, scratch):
    """OOF do fine-tune por dobra: cada dobra fine-tune a partir do pre-trained.
    So ve labels DENTRO do fold (o early-stopping usa val dentro do fold)."""
    oof = {}
    for seed in seeds:
        prob = np.full(len(y), np.nan)
        folds = make_folds(y, seed)
        for i, (tri, vai) in enumerate(folds):
            if i >= max_folds:
                break
            out = scratch / f"seed{seed}_fold{i}"
            out.mkdir(parents=True, exist_ok=True)
            try:
                m = _finetune(seed, cat_idx, ft)
                m.fit(Xtr.iloc[tri], y[tri], output_dir=out)
                prob[vai] = m.predict_proba(Xtr.iloc[vai])[:, 1]
                print(f"  ft seed {seed} fold {i}: ctx={ft['meta_dataset']}", flush=True)
            except (torch.cuda.OutOfMemoryError, TabPFNCUDAOutOfMemoryError) as e:
                # TabPFNCUDAOutOfMemoryError herda de TabPFNError, nao de
                # torch.cuda.OutOfMemoryError (LICOES #54): filtrar so pelo
                # segundo deixa o fallback morto em silencio.
                print(f"  OOM ctx={ft['meta_dataset']}: {type(e).__name__}", flush=True)
                raise
        oof[seed] = prob
        mask = ~np.isnan(prob)
        print(f"  finetune seed {seed}: acc {accuracy_score(y[mask], prob[mask] > 0.5):.5f} "
              f"({mask.sum()} linhas)")
    return oof


def nb_paired(deltas: np.ndarray, n_tr: int, n_te: int) -> dict:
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
    if delta_mean >= mde:
        return "entra" if ci_low > 0 else "inconclusivo"
    return "inconclusivo"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if not os.environ.get("TABPFN_TOKEN"):
        raise SystemExit(
            "TABPFN_TOKEN ausente. O eixo de fine-tuning do TabPFN v3.5 esta "
            "bloqueado no token do usuario (Prior Labs, ux.priorlabs.ai). "
            "export TABPFN_TOKEN=<token> e rode de novo. "
            "A ferramenta esta pronta; so falta a chave."
        )

    seeds = SEEDS[:1] if args.smoke else SEEDS
    max_folds = 1 if args.smoke else 5
    ft = dict(FT_FULL, epochs=2 if args.smoke else 30,
              early_stopping_patience=2 if args.smoke else 8,
              meta_dataset=4096, n_estimators=2)

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    Xtr, Xte, cat_idx = _prep(fs)
    fs.Xtr = Xtr
    y = fs.y
    n_tr, n_te = len(train) - len(train) // 5, len(train) // 5

    print(f"features: {Xtr.shape[1]} colunas ({len(cat_idx)} categoricas) | "
          f"seeds {seeds} | dobras {max_folds} | fine-tune {ft}")
    scratch = ROOT / "scratch_finetune"

    print("rodando catboost (referencia)...")
    oof_cat = {}
    for seed in seeds:
        prob = np.full(len(y), np.nan)
        m = _catboost(seed)
        folds = make_folds(y, seed)
        for i, (tri, vai) in enumerate(folds):
            if i >= max_folds:
                break
            m.fit(Xtr.iloc[tri], y[tri])
            prob[vai] = m.predict_proba(Xtr.iloc[vai])[:, 1]
        oof_cat[seed] = prob
        mask = ~np.isnan(prob)
        print(f"  catboost seed {seed}: acc {accuracy_score(y[mask], prob[mask] > 0.5):.5f}")

    print("rodando tabpfn v3.5 FINE-TUNED por dobra...")
    oof_ft = run_oof_ft(Xtr, y, cat_idx, seeds, max_folds, ft, scratch)

    per_seed = {}
    for seed in seeds:
        p, q = oof_cat[seed], oof_ft[seed]
        mask = ~np.isnan(p) & ~np.isnan(q)
        acc_c = float(accuracy_score(y[mask], p[mask] > 0.5))
        acc_f = float(accuracy_score(y[mask], q[mask] > 0.5))
        ea, eb = (p[mask] > 0.5) != y[mask], (q[mask] > 0.5) != y[mask]
        oracle = float(1 - (ea & eb).sum() / mask.sum())
        blended = (p[mask] + q[mask]) / 2
        acc_b = float(accuracy_score(y[mask], blended > 0.5))
        per_seed[seed] = {
            "n": int(mask.sum()),
            "acc_catboost": round(acc_c, 5),
            "acc_ft": round(acc_f, 5),
            "delta_ft": round(acc_f - acc_c, 5),
            "delta_blend": round(acc_b - acc_c, 5),
            "jaccard_errors": round(float((ea & eb).sum() / max((ea | eb).sum(), 1)), 4),
            "oracle_pair": round(oracle, 5),
        }

    deltas = np.array([per_seed[s]["delta_ft"] for s in seeds])
    deltas_b = np.array([per_seed[s]["delta_blend"] for s in seeds])
    test_ = nb_paired(deltas, n_tr, n_te) if len(deltas) > 1 else {
        "mean": float(deltas[0]), "se_corrected": float("nan"),
        "p_value": float("nan"), "ci95_corrected": [float("nan")] * 2}
    test_b = nb_paired(deltas_b, n_tr, n_te) if len(deltas_b) > 1 else {
        "mean": float(deltas_b[0]), "se_corrected": float("nan"),
        "p_value": float("nan"), "ci95_corrected": [float("nan")] * 2}

    mde = json.loads((ROOT / "reports" / "power_check.json").read_text())[
        "mde80"]["corrected_r1"]
    out = {
        "probe": "tabpfn_v35_finetune_vs_catboost",
        "design": {"seeds": seeds, "folds": max_folds, "n": len(y),
                   "features": BASELINE_GROUPS, "n_features": int(Xtr.shape[1]),
                   "finetune": ft},
        "per_seed": {str(k): v for k, v in per_seed.items()},
        "paired_ft": test_,
        "paired_blend": test_b,
        "mde_corrected_r1": mde,
        "verdict_ft": verdict(test_["mean"], test_["ci95_corrected"][0], mde),
        "verdict_blend": verdict(test_b["mean"], test_b["ci95_corrected"][0], mde),
    }
    REPORT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")

    print("\nresultado por seed:")
    for s, v in per_seed.items():
        print(f"  seed {s}: cat {v['acc_catboost']:.5f} | ft {v['acc_ft']:.5f} "
              f"| delta {v['delta_ft']:+.5f} | blend {v['delta_blend']:+.5f} "
              f"| Jaccard {v['jaccard_errors']:.3f} | oraculo {v['oracle_pair']:.5f}")
    print(f"\npareado fine-tune: delta {test_['mean']:+.5f} "
          f"IC95corr {test_['ci95_corrected']} p {test_['p_value']:.4f}")
    print(f"pareado blend    : delta {test_b['mean']:+.5f} "
          f"IC95corr {test_b['ci95_corrected']} p {test_b['p_value']:.4f}")
    print(f"MDE80 corrigido {mde:.5f}")
    print(f"veredito fine-tune: {out['verdict_ft']} | blend: {out['verdict_blend']}")
    print(f"escrito: {REPORT}")


if __name__ == "__main__":
    main()
