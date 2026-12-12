"""Geracao da submissao (FASE 5/6) com validacao local completa.

Modelo: CatBoost com as features de BASELINE_GROUPS, que e o melhor medido em
3 seeds x 5 folds: 0.81541 +/- 0.00649. A predicao final e a MEDIA DE
PROBABILIDADES de 5 seeds (seed averaging).

Decisoes, e o porque de cada uma:

- Features de `features.py` (BASELINE_GROUPS). Nenhum dos 24 grupos testados
  ganhou no teste pareado; adicionar seria ruido.
- `tau = 0.5`. O limiar escolhido por validacao aninhada PERDEU nas 3 seeds
  (-0.00226 em media, `src/nested_tau.py`), entao o padrao fica.
- MEDIA DE SEEDS, medida: +0.00353 de acuracia OOF (3/3 seeds positivas,
  `reports/stack_probe.json`, bloco `seed_average`). Mecanismo e reducao de
  variancia: 8.8% das linhas trocam de classe entre seeds, entao ha superficie.
  Cada linha e predita por modelos que nao a viram, entao a estimativa e
  conservadora.
- SEM blend com outras familias: Jaccard de erro 0.51-0.68 (erros diferentes),
  mas media, mediana, calibracao e stack todos <= +0.0004 e negativos em alguma
  seed (`reports/error_agreement.json`, `reports/stack_probe.json`).
- SEM pos-processamento de celula. A celula G/800-1200/S custa -6.14 pontos
  forcada; como feature, -0.002.
- SEM override das regras deterministicas: `src/rules_audit.py` mediu +1/+2/+2
  acertos em 3 seeds (+0.00019 global, ~2 casos em 8693). Positivo em 3/3 mas
  abaixo de qualquer limiar pratico; fica fora para nao codificar um efeito que
  e indistinguivel de ruido.

Validacao local (o aceite da FASE 6): 4277 linhas, PassengerId batendo 1:1 com
`sample_submission.csv`, `Transported` como string `True`/`False`.

Uso:
    .venv/bin/python src/predict.py            # gera submission.csv
    .venv/bin/python src/predict.py --check    # so valida o arquivo existente
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import BASELINE_GROUPS, build_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
OUT = ROOT / "submission.csv"
REPORT = ROOT / "reports" / "submission.json"
SEEDS = [42, 7, 2024, 1, 2]
CV_EXPECTED = 0.81541          # media por seed, 3 seeds x 5 folds OOF
CV_SEED_AVG_GAIN = 0.00353     # medido: reports/stack_probe.json, seed_average


def _strcat(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "nan").astype(str)


def train_full() -> tuple[pd.DataFrame, np.ndarray, list[str], dict]:
    from catboost import CatBoostClassifier

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)

    cats = [c for c in fs.X_train.columns if str(fs.X_train[c].dtype) == "category"]
    Xtr, Xte = fs.X_train.copy(), fs.X_test.copy()
    for c in cats:
        Xtr[c] = _strcat(Xtr[c])
        Xte[c] = _strcat(Xte[c])

    preds = []
    for seed in SEEDS:
        m = CatBoostClassifier(
            iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
            random_seed=seed, verbose=0, allow_writing_files=False,
        )
        m.fit(Xtr, fs.y, cat_features=cats)
        preds.append(m.predict_proba(Xte)[:, 1])

    P = np.vstack(preds)
    prob = P.mean(axis=0)
    votes = (P > 0.5).astype(int)
    stats = dict(
        n_seeds=len(SEEDS),
        flip_rate_test=round(float((votes.any(0) != votes.all(0)).mean()), 4),
        unanimity_test=round(float(((votes.mean(0) == 0) | (votes.mean(0) == 1)).mean()), 4),
    )
    return pd.read_csv(DATA / "test.csv"), prob, cats, stats


def write_submission(test: pd.DataFrame, prob: np.ndarray) -> pd.DataFrame:
    sub = pd.DataFrame({
        "PassengerId": test.PassengerId,
        "Transported": np.where(prob > 0.5, "True", "False"),
    })
    sub.to_csv(OUT, index=False)
    return sub


def validate() -> dict:
    """Aceite da FASE 6: contagem, ids 1:1, formato, e distribuicao plausivel."""
    checks: list[tuple[str, bool, str]] = []

    if not OUT.exists():
        return {"ok": False, "checks": [["arquivo existe", False, str(OUT)]]}

    sub = pd.read_csv(OUT, dtype={"Transported": str}, keep_default_na=False)
    sample = pd.read_csv(DATA / "sample_submission.csv")
    test = pd.read_csv(DATA / "test.csv")

    checks.append(("colunas == ['PassengerId','Transported']",
                   list(sub.columns) == ["PassengerId", "Transported"], str(list(sub.columns))))
    checks.append(("4277 linhas", len(sub) == 4277, str(len(sub))))
    checks.append(("PassengerId 1:1 com sample_submission",
                   set(sub.PassengerId) == set(sample.PassengerId),
                   f"{len(set(sub.PassengerId))} ids unicos"))
    checks.append(("PassengerId 1:1 com test.csv",
                   set(sub.PassengerId) == set(test.PassengerId),
                   f"{len(test)} no test"))
    checks.append(("ordem dos ids preservada",
                   bool((sub.PassengerId.values == sample.PassengerId.values).all()),
                   "comparado com sample_submission"))
    vals = set(sub.Transported.unique())
    checks.append(("valores so 'True'/'False' (string)",
                   vals <= {"True", "False"}, str(sorted(vals))))
    rate = float((sub.Transported == "True").mean())
    checks.append(("taxa de True em 0.45..0.56 (train = 0.5036)",
                   0.45 <= rate <= 0.56, f"{rate:.4f}"))
    checks.append(("sem nulos", int(sub.isna().sum().sum()) == 0,
                   str(int(sub.isna().sum().sum()))))

    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    ok = all(c[1] for c in checks)
    return {"ok": ok, "checks": checks, "sha256": sha, "true_rate": round(rate, 5),
            "rows": int(len(sub))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if not args.check:
        test, prob, cats, stats = train_full()
        sub = write_submission(test, prob)
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(dict(
            model="catboost_seedavg", seeds=SEEDS, features=BASELINE_GROUPS,
            n_categorical_features=int(len(cats)),
            tau=0.5, cv_expected=CV_EXPECTED,
            cv_seed_avg_gain=CV_SEED_AVG_GAIN,
            n_true=int((sub.Transported == "True").sum()),
            n_false=int((sub.Transported == "False").sum()),
            **stats,
        ), indent=1) + "\n")
        print(f"escrito: {OUT}  ({len(sub)} linhas, "
              f"{(sub.Transported == 'True').mean():.4f} True)")

    res = validate()
    print("\n=== validacao local ===")
    for name, ok, detail in res["checks"]:
        print(f"  [{'OK' if ok else 'FALHA'}] {name}: {detail}")
    if "sha256" in res:
        print(f"\nsha256: {res['sha256']}")
    print("VALIDACAO: OK" if res["ok"] else "VALIDACAO: FALHOU")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
