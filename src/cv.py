"""Harness de validacao cruzada com teste pareado de significancia.

Duas coisas que este modulo garante:

1. A pipeline base reproduz o baseline documentado (0.80962 +/- 0.00447) com
   seed 42 e 5 folds, dentro de 0.001. Se nao reproduzir, nada depois vale.
2. Comparar duas features nao e olhar duas medias: e um teste pareado nas
   mesmas dobras. `paired_test` usa t de Student (scipy.stats.ttest_rel) sobre
   a diferenca por dobra e reporta o intervalo de confianca. Delta cujo IC
   contem zero nao e ganho.

Uso:
    .venv/bin/python src/cv.py             # so valida a reproducao do baseline
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from features import FeatureSet, build_features

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
DOCS = ROOT / "docs"

DOCUMENTED_BASELINE = {"cv_mean": 0.80962, "cv_std": 0.00447}
REPRODUCTION_TOL = 0.001


@dataclass
class CVResult:
    name: str
    fold_scores: list[float]

    @property
    def mean(self) -> float:
        return float(np.mean(self.fold_scores))

    @property
    def std(self) -> float:
        return float(np.std(self.fold_scores))

    def __str__(self) -> str:
        return f"{self.name}: {self.mean:.5f} +/- {self.std:.5f}"


def make_folds(y: np.ndarray, seed: int, n_splits: int = 5) -> list[tuple]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_csv(DATA / "train.csv"),
        pd.read_csv(DATA / "test.csv"),
    )


def default_model(seed: int = 42):
    """Configuracao que reproduz o baseline documentado."""
    import lightgbm as lgb

    return lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        random_state=seed,
        verbose=-1,
    )


def cross_validate(
    fs: FeatureSet,
    seed: int = 42,
    n_splits: int = 5,
    name: str = "baseline",
    model_factory=default_model,
) -> CVResult:
    scores = []
    for tri, vai in make_folds(fs.y, seed, n_splits):
        model = model_factory(seed)
        model.fit(fs.X_train.iloc[tri], fs.y[tri])
        pred = model.predict(fs.X_train.iloc[vai])
        scores.append(float(accuracy_score(fs.y[vai], pred)))
    return CVResult(name=name, fold_scores=scores)


def paired_test(a: CVResult, b: CVResult) -> dict:
    """Teste pareado t de Student sobre a diferenca por dobra.

    H0: media das diferencas = 0. Como as dobras sao as mesmas, este e o teste
    correto — comparar medias independentes desperdica o emparelhamento.
    """
    assert len(a.fold_scores) == len(b.fold_scores), "dobras diferentes"
    diff = np.array(b.fold_scores) - np.array(a.fold_scores)
    n = len(diff)
    if np.allclose(diff, 0):
        return {"delta": 0.0, "p_value": 1.0, "ci95": [0.0, 0.0], "n": n, "sig": False}
    res = stats.ttest_rel(b.fold_scores, a.fold_scores)
    se = diff.std(ddof=1) / np.sqrt(n)
    if se == 0:
        ci = [float(diff.mean()), float(diff.mean())]
    else:
        tcrit = stats.t.ppf(0.975, df=n - 1)
        ci = [float(diff.mean() - tcrit * se), float(diff.mean() + tcrit * se)]
    return {
        "delta": float(diff.mean()),
        "p_value": float(res.pvalue),
        "ci95": ci,
        "n": n,
        "sig": bool(res.pvalue < 0.05 and (ci[0] > 0 or ci[1] < 0)),
    }


def multi_seed(
    groups: list[str] | None,
    seeds: list[int],
    name: str = "cfg",
    model_factory=default_model,
) -> tuple[CVResult, list[CVResult]]:
    train, test = load_datasets()
    per_seed = []
    for seed in seeds:
        fs = build_features(train, test, groups)
        per_seed.append(cross_validate(fs, seed=seed, name=f"{name}_s{seed}", model_factory=model_factory))
    flat = [s for r in per_seed for s in r.fold_scores]
    agg = CVResult(name=name, fold_scores=flat)
    return agg, per_seed


def check_reproduction() -> int:
    """Aceite da FASE 2: reproduzir o baseline dentro de 0.001."""
    agg, per_seed = multi_seed(None, [42])
    r = per_seed[0]
    delta_mean = abs(r.mean - DOCUMENTED_BASELINE["cv_mean"])
    delta_std = abs(r.std - DOCUMENTED_BASELINE["cv_std"])
    print(f"dobras: {[round(s, 5) for s in r.fold_scores]}")
    print(f"CV seed 42: {r.mean:.5f} +/- {r.std:.5f}")
    print(f"documentado: {DOCUMENTED_BASELINE['cv_mean']:.5f} +/- {DOCUMENTED_BASELINE['cv_std']:.5f}")
    print(f"|delta media| = {delta_mean:.5f} (tolerancia {REPRODUCTION_TOL})")
    print(f"|delta desvio| = {delta_std:.5f}")
    ok = delta_mean <= REPRODUCTION_TOL
    print("REPRODUCAO: OK" if ok else "REPRODUCAO: FALHOU")
    if ok:
        out = DOCS / "baseline_repro.json"
        out.write_text(
            json.dumps(
                {
                    "fold_scores": [round(s, 5) for s in r.fold_scores],
                    "cv_mean": round(r.mean, 5),
                    "cv_std": round(r.std, 5),
                    "documented": DOCUMENTED_BASELINE,
                    "abs_delta_mean": round(delta_mean, 6),
                    "tol": REPRODUCTION_TOL,
                },
                indent=1,
            )
            + "\n"
        )
        print(f"escrito: {out}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="valida reproducao do baseline")
    args = ap.parse_args()
    return check_reproduction()


if __name__ == "__main__":
    raise SystemExit(main())
