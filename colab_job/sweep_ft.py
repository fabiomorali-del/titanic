"""Sweep de hiperparametros do TabPFN v3.5 fine-tuned (eixo nunca medido).

Motivo: o run 20261212-204702-2eaa80 emitiu o aviso
  "`use_fixed_preprocessing_seed` should only be used if
   `n_estimators_finetune` == `n_estimators_validation` == `n_estimators_final_inference`"
porque o pipeline treina com n_estimators=2 e infere com 8 (defaults do
FinetunedTabPFNClassifier). O FT nunca foi varrido em hiperparametro nenhum:
epochs=30, lr=1e-5, patience=8, val_split=0.2, ctx=50000 e a receita herdada do
notebook "honesto" (src/tabpfn_finetune_probe.py:56) e nunca confrontada com
variantes.

Desenho: 1 DOBRA so (split estratificado fixo seed=42), varios configs, medindo
val-acc. Barato o bastante para caber no Colab e no GPU local de 6 GB.

AVISO DE VALIDADE: 1 dobra tem ruido de amostragem grande; serve para
TRIAGEM (descartar configs obviamente piores), nao para decidir ganho fino.
Qualquer config que sobreviver tem que ir depois para 3 seeds x 5 dobras no
job.py antes de virar submissao.

Saida: $HERMES_COLAB_OUTPUT_DIR/sweep_ft.json com {config: acc} + o baseline
(epochs=30, lr=1e-5) medido na MESMA dobra, para comparacao pareada.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("TITANIC_DATA", HERE / "data"))
OUT = Path(os.environ.get("HERMES_COLAB_OUTPUT_DIR", HERE / "outputs"))
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42          # split fixo: todos os configs veem a MESMA dobra
CTX_CHAIN = (50_000, 16_384, 8_192, 4_096)  # cai para o proximo em OOM
RESULT = OUT / "sweep_ft.json"
SMOKE = os.environ.get("SWEEP_SMOKE") == "1"


def log(m: str) -> None:
    print(m, flush=True)


# --- shim: tabpfn importa is_pandas_df, removido no sklearn 1.10 -----------
import sklearn.utils  # noqa: E402
import types  # noqa: E402

try:
    _skdf = sklearn.utils._dataframe
except AttributeError:
    _skdf = types.ModuleType("sklearn.utils._dataframe")
    sys.modules["sklearn.utils._dataframe"] = _skdf
    sklearn.utils._dataframe = _skdf
for _n, _f in {
    "is_pandas_df": lambda X: isinstance(X, pd.DataFrame),
    "is_df_or_series": lambda X: isinstance(X, (pd.DataFrame, pd.Series, pd.Index)),
    "is_pandas_df_or_series": lambda X: isinstance(X, (pd.DataFrame, pd.Series, pd.Index)),
    "is_polars_df": lambda X: hasattr(X, "collect_schema"),
    "is_polars_df_or_series": lambda X: hasattr(X, "collect_schema"),
    "is_pyarrow_data": lambda X: hasattr(X, "to_pandas"),
}.items():
    if not hasattr(_skdf, _n):
        setattr(_skdf, _n, _f)


# Configs a varrer. Cada um e um override sobre a receita base.
# Ordem: primeiro os que o proprio run sinalizou (n_estimators), depois
# capacidade (epochs), depois passo/regularizacao.
BASE = dict(epochs=30, learning_rate=1e-5, early_stopping=True,
            early_stopping_patience=8, validation_split_ratio=0.2)

CONFIGS: dict[str, dict] = {
    "base": {},
    # o aviso do run: treina com 2, infere com 8. Igualar deve alinhar o que o
    # early-stopping ve com o que a inferencia usa.
    "n_est_all_8": {"n_estimators_finetune": 8, "n_estimators_validation": 8,
                    "n_estimators_final_inference": 8},
    "n_est_all_4": {"n_estimators_finetune": 4, "n_estimators_validation": 4,
                    "n_estimators_final_inference": 4},
    "n_est_ft_4_inf_8": {"n_estimators_finetune": 4, "n_estimators_validation": 4},
    # a loss oscila 0.32-0.39 sem convergir (VERIFICADO no run.log): ou falta
    # epoca, ou o passo esta alto demais.
    "epochs_60": {"epochs": 60},
    "lr_3e-6": {"learning_rate": 3e-6},
    "lr_3e-5": {"learning_rate": 3e-5},
    # validacao dentro do fit: 0.2 e a receita; o FT ve 80% da dobra para treinar.
    "val_split_0.1": {"validation_split_ratio": 0.1},
    "val_split_0.3": {"validation_split_ratio": 0.3},
    # combinacao dos dois sinais mais fortes, se cada um sozinho ajudar
    "n_est_8_epochs_60": {"n_estimators_finetune": 8, "n_estimators_validation": 8,
                          "n_estimators_final_inference": 8, "epochs": 60},
}


def build_features_safe(train: pd.DataFrame, test: pd.DataFrame):
    sys.path.insert(0, str(HERE))
    from features import BASELINE_GROUPS, build_features
    return build_features(train, test, BASELINE_GROUPS)


def prep(fs):
    Xtr, Xte = fs.X_train.copy(), fs.X_test.copy()
    cat_idx: list[int] = []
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


def find_data() -> Path:
    for c in (Path(os.environ.get("TITANIC_DATA", "")), DATA,
              HERE / "data", Path.cwd() / "data"):
        if c and (c / "train.csv").exists():
            return c
    raise FileNotFoundError("train.csv nao encontrado")


def fit_config(name: str, over: dict, Xtr, y, cat_idx, tri, vai) -> dict:
    import gc
    import torch
    from tabpfn.finetuning import FinetunedTabPFNClassifier
    from tabpfn.constants import ModelVersion
    try:
        from tabpfn.finetuning import OOM as _OOM
    except Exception:  # noqa: BLE001
        _OOM = (RuntimeError,)
    if isinstance(_OOM, type):
        OOM = (torch.cuda.OutOfMemoryError, _OOM)
    elif isinstance(_OOM, (tuple, list)):
        OOM = (torch.cuda.OutOfMemoryError,) + tuple(_OOM)
    else:
        OOM = (torch.cuda.OutOfMemoryError,)
    # TabPFNCUDAOutOfMemoryError nao herda de torch.cuda.OutOfMemoryError e o
    # import de `OOM` acima pode falhar (shim do sklearn), entao ela caia no
    # except generico e NAO disparava o recuo de ctx. Detecta pelo nome.
    def _is_oom(exc: BaseException) -> bool:
        if isinstance(exc, OOM):
            return True
        n = type(exc).__name__.lower()
        s = str(exc).lower()
        return ("outofmemory" in n or "out_of_memory" in n
                or "out of memory" in s or "cuda oom" in s)

    kwargs = {**BASE, **over}
    kwargs.setdefault("use_fixed_preprocessing_seed", True)
    if SMOKE:
        kwargs["epochs"] = 1
    last = None
    for ctx in CTX_CHAIN:
        try:
            m = FinetunedTabPFNClassifier(
                device="cuda", model_version=ModelVersion.V3_5,
                extra_classifier_kwargs={"categorical_features_indices": cat_idx},
                random_state=SEED, use_activation_checkpointing=True,
                n_finetune_ctx_plus_query_samples=ctx, **kwargs)
            m.fit(Xtr.iloc[tri], y[tri])
            # predict_proba em lotes: o erro de OOM do tabpfn nomeia esta causa
            # ("CUDA out of memory with 1,390 test samples ... split into
            # batches"). O fit cabe, a inferencia do fold inteiro nao.
            p = np.concatenate([
                m.predict_proba(Xtr.iloc[vai][i:i + 50])[:, 1]
                for i in range(0, len(vai), 50)])
            acc = float(((p >= 0.5) == y[vai]).mean())
            rec = {"config": name, "overrides": over, "ctx": ctx,
                   "acc": round(acc, 5), "ok": True}
            np.save(OUT / f"prob_{name}.npy", p)
            del m
            gc.collect()
            torch.cuda.empty_cache()
            return rec
        except Exception as exc:  # noqa: BLE001
            if not _is_oom(exc):
                gc.collect()
                torch.cuda.empty_cache()
                return {"config": name, "overrides": over, "ok": False,
                        "error": f"{type(exc).__name__}: {exc}"[:300]}
            last = f"OOM ctx={ctx}: {type(exc).__name__}"
            log(f"  [oom] {name} ctx={ctx}, reduzindo")
            gc.collect()
            torch.cuda.empty_cache()
    return {"config": name, "overrides": over, "ok": False,
            "error": last or "nenhum ctx coube"}


def main() -> int:
    token = os.environ.get("TABPFN_TOKEN", "").strip()
    if not token:
        # Ordem: env -> arquivo local do repo (gitignored, viaja no bundle) ->
        # cache absoluto deste host (que NAO existe no Colab).
        for cand in (HERE / "tabpfn_token.txt",
                     Path("/home/fabio/.hermes/cache/scratch/.tok")):
            if cand.exists():
                token = cand.read_text().strip()
                break
    if not token:
        (OUT / "sweep_ft.json").write_text(json.dumps({"error": "no_token"}, indent=2))
        log("SEM TOKEN: abortando")
        return 2
    os.environ["TABPFN_TOKEN"] = token
    os.environ.setdefault("TABPFN_NO_BROWSER", "1")

    d = find_data()
    train = pd.read_csv(d / "train.csv")
    test = pd.read_csv(d / "test.csv")
    fs = build_features_safe(train, test)
    Xtr, Xte, cat_idx = prep(fs)
    y = np.asarray(fs.y).astype(int).ravel()
    log(f"X {Xtr.shape} | cat {len(cat_idx)} | pos {y.mean():.4f}")

    # UMA dobra estratificada, fixa para todos os configs (pareado).
    from sklearn.model_selection import StratifiedKFold
    tri, vai = next(StratifiedKFold(5, shuffle=True, random_state=SEED)
                    .split(np.zeros(len(y)), y))
    log(f"dobra fixa: treino {len(tri)} | val {len(vai)} "
        f"(pos treino {y[tri].mean():.4f} val {y[vai].mean():.4f})")

    results: list[dict] = []
    if RESULT.exists():
        try:
            prev = json.loads(RESULT.read_text())
            results = prev.get("results", [])
            log(f"retomando: {len(results)} configs ja medidos")
        except json.JSONDecodeError:
            results = []
    done = {r["config"] for r in results}

    for name, over in CONFIGS.items():
        if name in done:
            log(f"[skip] {name} ja medido")
            continue
        # SWEEP_ONLY permite rodar UMA config por processo. Necessario no GPU
        # local: os pesos do TabPFN v3.5 (~4 GB) nao voltam ao allocator entre
        # configs, entao a 4a config em diante falha com OOM mesmo em ctx=4096.
        only = os.environ.get("SWEEP_ONLY", "").strip()
        if only and name != only:
            continue
        if SMOKE and name not in ("base", "n_est_all_8"):
            continue
        log(f"[fit] {name} {over or '(base)'} ...")
        rec = fit_config(name, over, Xtr, y, cat_idx, tri, vai)
        results.append(rec)
        RESULT.write_text(json.dumps(
            {"design": {"fold": "seed42/0", "ctx_chain": list(CTX_CHAIN),
                        "n_val": int(len(vai)), "base": BASE, "smoke": SMOKE,
                        "warning": "1 dobra = triagem, nao ganho fino"},
             "results": results}, indent=2) + "\n")
        if rec["ok"]:
            log(f"[ok ] {name}: acc={rec['acc']:.5f}")
        else:
            log(f"[ERR] {name}: {rec['error']}")

    base = next((r["acc"] for r in results if r["config"] == "base" and r["ok"]), None)
    if base is not None:
        log("\n=== delta vs base (mesma dobra) ===")
        for r in sorted(results, key=lambda x: -(x.get("acc") or 0)):
            if not r["ok"]:
                log(f"  {r['config']:22s} ERRO")
                continue
            log(f"  {r['config']:22s} acc={r['acc']:.5f} "
                f"delta={r['acc'] - base:+.5f}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
