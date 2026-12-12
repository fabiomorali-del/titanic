#!/usr/bin/env python3
"""Gera o notebook do Colab a partir das fontes do repo (nao duplica codigo).

Por que existe: o repo titanic NAO tem remote git (verificado 2026-12-12:
`git remote -v` vazio, `gh` sem auth), entao um notebook que faca
`git clone` do proprio repo falha no Colab. Este gerador embute
`src/features.py` byte-a-byte numa celula, mantendo o repo como fonte unica:
se features.py mudar, rode isto de novo.

Os dados (train/test) NAO sao embutidos: 1.1 MB de CSV em base64 deixaria o
notebook ilegivel. A celula de dados tenta, em ordem:
  1. arquivos ja no diretorio (upload manual previo);
  2. Kaggle API com token dos Secrets do Colab (KAGGLE_API_TOKEN);
  3. upload interativo (files.upload), com instrucao clara.

Uso:
    .venv/bin/python scripts/build_colab_nb.py
Saida: colab/spaceship_tabpfn_finetune.ipynb
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "src" / "features.py"
OUT = ROOT / "colab" / "spaceship_tabpfn_finetune.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


FEATURES_SRC = FEATURES.read_text()

INTRO = """
# Spaceship Titanic — TabPFN v3.5 fine-tuned por dobra (Colab GPU)

Alternativa ao kernel do Kaggle enquanto a cota de GPU está ocupada por outro
projeto. Mesmo desenho de `src/tabpfn_finetune_probe.py`: 3 seeds × 5 dobras,
CatBoost como referência, teste pareado Nadeau–Bengio, MDE pré-registrado
0.005119.

**Passos antes de rodar**

1. Runtime → Change runtime type → **GPU** (T4).
2. Ícone de chave (Secrets), à esquerda: crie `TABPFN_TOKEN` com o token do
   Prior Labs. Opcionalmente `KAGGLE_API_TOKEN` para baixar os CSVs sozinho —
   sem ele, a célula de dados pede upload dos dois arquivos.
3. Se ainda não aceitou a licença do v3.5: https://ux.priorlabs.ai

O notebook é autocontido: `features.py` vem embutido (cópia byte-a-byte de
`src/features.py`), então não precisa de git clone.

**O que este notebook NÃO faz:** não corta epochs nem subsampleia o treino. As
medições mostraram que subsamplear derruba a acc (0.815 → 0.80 → 0.77) e que o
tempo não é o gargalo (~4–6 min/dobra); o risco real é OOM, e o fallback baixa
só o contexto do meta-dataset.
"""

TOKEN_CELL = """
# 1. Token dos Secrets + checagem de GPU
import os

from google.colab import userdata

for _key in ("TABPFN_TOKEN", "KAGGLE_API_TOKEN"):
    try:
        os.environ[_key] = userdata.get(_key)
        print(f"{_key}: carregado")
    except Exception as e:
        print(f"{_key}: ausente ({type(e).__name__})")

os.environ["TABPFN_NO_BROWSER"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch  # noqa: E402

print("cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    _p = torch.cuda.get_device_properties(0)
    print(torch.cuda.get_device_name(0), f"{_p.total_memory / 1e9:.1f} GB")
else:
    print("SEM GPU: o braco TabPFN sera pulado (so CatBoost roda).")
"""

DEPS_CELL = """
# 2. Dependencias. O torch do Colab ja e CUDA — nao reinstalar.
!pip install -q tabpfn==10.3.0 catboost "scikit-learn<1.10"
"""

DATA_CELL = """
# 3. Dados: arquivos locais -> Kaggle API -> upload manual
import os
import subprocess
import sys
from pathlib import Path

D = Path("/content/dados")
D.mkdir(parents=True, exist_ok=True)
TRAIN, TEST = D / "train.csv", D / "test.csv"

def _have() -> bool:
    return TRAIN.exists() and TEST.exists()

if not _have() and os.environ.get("KAGGLE_API_TOKEN"):
    print("baixando do Kaggle via API...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle"], check=False)
    subprocess.run(["kaggle", "competitions", "download", "-c", "spaceship-titanic",
                    "-p", str(D), "--unzip"], check=False)

if not _have():
    print("Envie train.csv e test.csv (Kaggle: Spaceship Titanic -> Data).")
    from google.colab import files
    up = files.upload()
    for name in ("train.csv", "test.csv"):
        if name in up:
            (D / name).write_bytes(up[name])

assert _have(), "faltam train.csv/test.csv"
print("dados prontos:", TRAIN.stat().st_size, TEST.stat().st_size)
"""

SETUP_CELL = """
# 4. Shim do sklearn (LICOES #47) + imports
import gc
import json
import math
import sys
import time
import types

import numpy as np
import pandas as pd
import sklearn.utils

try:
    import sklearn.utils._dataframe as _skdf
except ModuleNotFoundError:
    _skdf = types.ModuleType("sklearn.utils._dataframe")
    sys.modules["sklearn.utils._dataframe"] = _skdf
    sklearn.utils._dataframe = _skdf

_SHIM = {
    "is_pandas_df": lambda X: isinstance(X, pd.DataFrame),
    "is_df_or_series": lambda X: isinstance(X, (pd.DataFrame, pd.Series, pd.Index)),
    "is_pandas_df_or_series": lambda X: isinstance(X, (pd.DataFrame, pd.Series, pd.Index)),
    "is_polars_df": lambda X: hasattr(X, "collect_schema"),
    "is_polars_df_or_series": lambda X: hasattr(X, "collect_schema"),
    "is_pyarrow_data": lambda X: hasattr(X, "to_pandas"),
}
for _n, _f in _SHIM.items():
    if not hasattr(_skdf, _n):
        setattr(_skdf, _n, _f)

from catboost import CatBoostClassifier
from scipy import stats
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from tabpfn.constants import ModelVersion
from tabpfn.errors import TabPFNCUDAOutOfMemoryError
from tabpfn.finetuning import FinetunedTabPFNClassifier

SEEDS = [42, 7, 2024]
MDE_R1 = 0.005119  # reports/power_check.json
HAS_TOKEN = bool(os.environ.get("TABPFN_TOKEN"))
# TabPFNCUDAOutOfMemoryError NAO herda de torch.cuda.OutOfMemoryError: filtrar
# so pelo do torch deixa o fallback morto em silencio (LICOES #54).
OOM = (torch.cuda.OutOfMemoryError, TabPFNCUDAOutOfMemoryError)

FT = dict(
    epochs=30, learning_rate=1e-5, early_stopping=True,
    early_stopping_patience=8, validation_split_ratio=0.2,
    n_finetune_ctx_plus_query_samples=50_000,
    n_estimators_finetune=2, n_estimators_validation=2,
    n_estimators_final_inference=8,
)
print("pronto | token:", HAS_TOKEN, "| cuda:", torch.cuda.is_available())
"""

FEATURES_CELL_HEADER = """
# 5. features.py — copia byte-a-byte de src/features.py (gerada por
#    scripts/build_colab_nb.py; NAO editar aqui, editar no repo)
"""

FEATURES_CELL_TAIL = """
print("features.py carregado | grupos:", len(FEATURE_GROUPS))
"""

BUILD_CELL = """
# 6. Features + codificacao de categorias
train = pd.read_csv(TRAIN)
test = pd.read_csv(TEST)
fs = build_features(train, test, BASELINE_GROUPS)


def prep(fs):
    Xtr, Xte = fs.X_train.copy(), fs.X_test.copy()
    cat_idx = []
    for j, col in enumerate(Xtr.columns):
        if str(Xtr[col].dtype) == "category" or Xtr[col].dtype == object:
            cats = pd.Index(sorted(set(Xtr[col].dropna().astype(str))
                                   | set(Xte[col].dropna().astype(str))))
            mp = {c: i for i, c in enumerate(cats)}
            Xtr[col] = Xtr[col].astype(str).map(mp)
            Xte[col] = Xte[col].astype(str).map(mp)
            cat_idx.append(j)
        else:
            Xtr[col] = pd.to_numeric(Xtr[col], errors="coerce")
            Xte[col] = pd.to_numeric(Xte[col], errors="coerce")
    return Xtr, Xte, cat_idx


Xtr, Xte, cat_idx = prep(fs)
y = fs.y
print("X", Xtr.shape, "| categoricas", len(cat_idx))


def make_folds(y, seed, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))
"""

CATBOOST_CELL = """
# 7. Braco A: CatBoost (referencia local medida: 0.811-0.816 por seed)
CB = dict(iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
          verbose=0, allow_writing_files=False)
oof_cat = {}
for seed in SEEDS:
    p = np.full(len(y), np.nan)
    for tri, vai in make_folds(y, seed):
        m = CatBoostClassifier(random_seed=seed, **CB)
        m.fit(Xtr.iloc[tri], y[tri])
        p[vai] = m.predict_proba(Xtr.iloc[vai])[:, 1]
    oof_cat[seed] = p
    print(f"catboost seed {seed}: {accuracy_score(y, p > 0.5):.5f}")
"""

FT_CELL = """
# 8. Braco B: TabPFN v3.5 fine-tuned dentro da dobra (OOF honesto)
#    O fit ve apenas labels do fold; o early-stopping usa split interno.
oof_ft = {}
if HAS_TOKEN and torch.cuda.is_available():
    for seed in SEEDS:
        p = np.full(len(y), np.nan)
        for i, (tri, vai) in enumerate(make_folds(y, seed)):
            t0, done = time.time(), False
            for ctx in (50_000, 16_384, 8_192, 4_096):
                try:
                    m = FinetunedTabPFNClassifier(
                        device="cuda", model_version=ModelVersion.V3_5,
                        extra_classifier_kwargs={"categorical_features_indices": cat_idx},
                        random_state=seed, use_activation_checkpointing=True,
                        **{**FT, "n_finetune_ctx_plus_query_samples": ctx})
                    m.fit(Xtr.iloc[tri], y[tri])
                    p[vai] = m.predict_proba(Xtr.iloc[vai])[:, 1]
                    print(f"  s{seed} f{i} ctx={ctx} acc={accuracy_score(y[vai], p[vai] > 0.5):.5f} "
                          f"{time.time() - t0:.0f}s")
                    done = True
                    break
                except OOM as e:
                    print(f"  OOM ctx={ctx} ({type(e).__name__}), reduzindo...")
                    gc.collect()
                    torch.cuda.empty_cache()
            if not done:
                raise RuntimeError(f"fold {i} da seed {seed} nao coube em nenhum ctx")
            del m
            gc.collect()
            torch.cuda.empty_cache()
        oof_ft[seed] = p
        print(f"finetune seed {seed}: {accuracy_score(y, p > 0.5):.5f}")
else:
    print("braco TabPFN pulado (sem token de licenca ou sem GPU)")
"""

PAIRED_CELL = """
# 9. Teste pareado Nadeau-Bengio + veredito contra o MDE pre-registrado
def nb_paired(d, n_tr, n_te):
    n = len(d)
    se = math.sqrt(d.var(ddof=1) * (1.0 / n + n_te / n_tr))
    t = d.mean() / se if se > 0 else 0.0
    return {"mean": float(d.mean()), "se_corrected": float(se), "t": float(t),
            "p_value": float(2 * stats.t.sf(abs(t), df=n - 1)),
            "ci95_corrected": [float(d.mean() - 1.96 * se),
                               float(d.mean() + 1.96 * se)]}


def verdict(mu, lo):
    if mu < 0:
        return "sai"
    if mu >= MDE_R1:
        return "entra" if lo > 0 else "inconclusivo"
    return "inconclusivo"


OUT_RES = {"seeds": SEEDS, "has_token": HAS_TOKEN, "per_seed": {}}
if oof_ft:
    for seed in SEEDS:
        a, b = oof_cat[seed], oof_ft[seed]
        msk = ~np.isnan(a) & ~np.isnan(b)
        ac = accuracy_score(y[msk], a[msk] > 0.5)
        af = accuracy_score(y[msk], b[msk] > 0.5)
        ab = accuracy_score(y[msk], (a[msk] + b[msk]) / 2 > 0.5)
        OUT_RES["per_seed"][str(seed)] = {
            "acc_catboost": round(float(ac), 5), "acc_ft": round(float(af), 5),
            "delta_ft": round(float(af - ac), 5),
            "delta_blend": round(float(ab - ac), 5)}
        print(f"seed {seed}: cat {ac:.5f} | ft {af:.5f} | delta {af - ac:+.5f}")

    d_ft = np.array([OUT_RES["per_seed"][str(s)]["delta_ft"] for s in SEEDS])
    d_bl = np.array([OUT_RES["per_seed"][str(s)]["delta_blend"] for s in SEEDS])
    n_tr, n_te = len(y) - len(y) // 5, len(y) // 5
    t_ft, t_bl = nb_paired(d_ft, n_tr, n_te), nb_paired(d_bl, n_tr, n_te)
    OUT_RES.update({"paired_ft": t_ft, "paired_blend": t_bl,
                    "mde_corrected_r1": MDE_R1,
                    "verdict_ft": verdict(t_ft["mean"], t_ft["ci95_corrected"][0]),
                    "verdict_blend": verdict(t_bl["mean"], t_bl["ci95_corrected"][0])})
    print(f"\\npareado ft    : {t_ft['mean']:+.5f} IC95 {t_ft['ci95_corrected']} "
          f"p {t_ft['p_value']:.4f} -> {OUT_RES['verdict_ft']}")
    print(f"pareado blend : {t_bl['mean']:+.5f} IC95 {t_bl['ci95_corrected']} "
          f"p {t_bl['p_value']:.4f} -> {OUT_RES['verdict_blend']}")
    print(f"MDE80 corrigido: {MDE_R1:.5f}")
else:
    print("sem braco TabPFN: nada a comparar; CatBoost serviu de linha de base.")

open("/content/resultado_colab.json", "w").write(
    json.dumps(OUT_RES, indent=2, ensure_ascii=False))
print("escrito: /content/resultado_colab.json")
"""

SUBMIT_CELL = """
# 10. Submission com o braco vencedor + download
best = max(SEEDS, key=lambda s: accuracy_score(y, oof_ft[s] > 0.5)) if oof_ft else SEEDS[0]

if oof_ft:
    m = FinetunedTabPFNClassifier(
        device="cuda", model_version=ModelVersion.V3_5,
        extra_classifier_kwargs={"categorical_features_indices": cat_idx},
        random_state=best, use_activation_checkpointing=True, **FT)
    m.fit(Xtr, y)
    pred = m.predict_proba(Xte)[:, 1] > 0.5
    tag = f"tabpfn35-ft-s{best}"
else:
    m = CatBoostClassifier(random_seed=best, **CB)
    m.fit(Xtr, y)
    pred = m.predict_proba(Xte)[:, 1] > 0.5
    tag = f"catboost-s{best}"

sub = pd.DataFrame({"PassengerId": test.PassengerId, "Transported": pred})
sub.to_csv("/content/submission.csv", index=False)
print("submission.csv escrito:", tag, "| n =", len(sub))

from google.colab import files
files.download("/content/submission.csv")
files.download("/content/resultado_colab.json")
"""


def build() -> dict:
    cells = [
        md(INTRO),
        code(TOKEN_CELL),
        code(DEPS_CELL),
        code(DATA_CELL),
        code(SETUP_CELL),
        code(FEATURES_CELL_HEADER + "\n" + FEATURES_SRC + "\n" + FEATURES_CELL_TAIL),
        code(BUILD_CELL),
        code(CATBOOST_CELL),
        code(FT_CELL),
        code(PAIRED_CELL),
        code(SUBMIT_CELL),
    ]
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"name": OUT.name, "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nb = build()
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    n_code = sum(1 for c in nb["cells"] if c["cell_type"] == "code")
    print(f"escrito: {OUT} | {len(nb['cells'])} células ({n_code} de código)")
    print(f"features.py embutido: {len(FEATURES_SRC)} chars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
