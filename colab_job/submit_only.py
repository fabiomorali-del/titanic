#!/usr/bin/env python3
"""So a submissao: um fit do TabPFN FT no train inteiro + predicao do test.

Motivo: o run 20261212-170055-7a3a26 completou o OOF das 3 seeds (0.8263/0.8247/
0.8257) mas morreu no fit final por limite de sessao do Colab, e a submissao nunca
saiu. Este job nao repete o OOF (ja esta em state.json): faz so o fit final.

Nao reutiliza o job.py porque ele refaz 15 fits de OOF (~45 min). Aqui e 1 fit.

Saida: outputs/submission.csv + outputs/final.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("TITANIC_DATA", HERE / "data"))
OUT = Path(os.environ.get("HERMES_COLAB_OUTPUT_DIR", HERE / "outputs"))
OUT.mkdir(parents=True, exist_ok=True)
TOKEN = os.environ.get("TABPFN_TOKEN", "").strip() or (
    Path("/home/fabio/.hermes/cache/scratch/.tok").read_text().strip()
    if Path("/home/fabio/.hermes/cache/scratch/.tok").exists() else "")

SEEDS = [42, 7, 2024]   # media das 3 (OOF 0.82756, VERIFICADO em reports/blend_formulas_probe.json)
BASELINE_GROUPS = ["BASE", "SPEND_LOG", "TOTAL", "CABIN_NUM", "CABIN_COUNT", "POS"]
FT = dict(epochs=30, learning_rate=1e-5, early_stopping=True,
          early_stopping_patience=8, validation_split_ratio=0.2)


def log(m: str) -> None:
    print(m, flush=True)


CTXS = (50_000, 16_384, 8_192, 4_096)


def fit_one(seed: int, Xtr, y, cat_idx):
    """1 fit full-train no ctx maior que couber. Retorna (model, ctx_usado)."""
    import torch
    from tabpfn.finetuning import FinetunedTabPFNClassifier
    from tabpfn.constants import ModelVersion
    try:
        from tabpfn.finetuning import OOM
    except Exception:  # noqa: BLE001
        OOM = (RuntimeError,)
    for c in CTXS:
        try:
            log(f"fit s{seed} ctx={c} ...")
            m = FinetunedTabPFNClassifier(
                device="cuda", model_version=ModelVersion.V3_5,
                extra_classifier_kwargs={"categorical_features_indices": cat_idx},
                random_state=seed, use_activation_checkpointing=True,
                n_finetune_ctx_plus_query_samples=c, **FT)
            m.fit(Xtr, y)
            return m, c
        except OOM:
            log(f"OOM s{seed} ctx={c}, reduzindo")
            m = None
            import gc
            gc.collect()
            torch.cuda.empty_cache()
    return None, None


def find_data() -> Path:
    for c in (Path(os.environ.get("TITANIC_DATA", "")), DATA,
              HERE / "data", HERE / "data" / "shared", Path.cwd() / "data"):
        if c and (c / "train.csv").exists():
            return c
    raise FileNotFoundError("train.csv nao encontrado")


def main() -> int:
    sys.path.insert(0, str(HERE))
    from features import build_features

    d = find_data()
    train = pd.read_csv(d / "train.csv")
    test = pd.read_csv(d / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)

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

    y = np.asarray(fs.y).astype(int).ravel()
    log(f"X {Xtr.shape} | cat {len(cat_idx)} | token={bool(TOKEN)}")

    if not TOKEN:
        log("SEM TOKEN: abortando (nao ha como rodar o FT)")
        (OUT / "final.json").write_text(json.dumps({"error": "no_token"}, indent=2))
        return 2

    os.environ["TABPFN_TOKEN"] = TOKEN
    os.environ.setdefault("TABPFN_NO_BROWSER", "1")

    # 3 fits full-train (1 por seed) + media de probabilidades no test.
    # VERIFICADO em OOF: media = 0.82756 > single s42 = 0.82630
    # (reports/blend_formulas_probe.json; IAS-B: "gastar o orcamento em
    # seed-averaging do FT, nao em fusao").
    probs, used = [], {}
    for seed in SEEDS:
        m, ctx = fit_one(seed, Xtr, y, cat_idx)
        if m is None:
            log(f"s{seed}: OOM em todos os ctx, pulando seed")
            continue
        probs.append(m.predict_proba(Xte)[:, 1])
        used[str(seed)] = ctx
        del m
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    if not probs:
        (OUT / "final.json").write_text(json.dumps({"error": "oom_all_ctx"}, indent=2))
        log("FALHA: nenhum seed coube em nenhum ctx")
        return 3

    p = np.mean(probs, axis=0)
    pred = p > 0.5
    ok_seeds = [s for s in SEEDS if str(s) in used]
    tag = (f"tabpfn35-ft-avg-{''.join(map(str, ok_seeds))}"
           if len(ok_seeds) > 1 else f"tabpfn35-ft-s{ok_seeds[0]}")
    sub = pd.DataFrame({"PassengerId": test.PassengerId, "Transported": pred})
    sub.to_csv(OUT / "submission.csv", index=False)
    np.save(OUT / "test_prob.npy", p)

    # OOF de referencia do MESMO pipeline (para o teste barato de correcao do
    # submit_csv.py parar por diretario: oof.npz ao lado da submission).
    oof_ref = Path(os.environ.get("OOF_REF", str(HERE / "colab_runs" /
              "20261212-170055-7a3a26" / "outputs" / "oof.npz")))
    oof_ref_info: dict = {}
    if oof_ref.exists():
        z = np.load(oof_ref, allow_pickle=True)
        yv = np.asarray(z["y"]).astype(int)
        ftk = [k for k in z.keys() if k.startswith("ft_")]
        ck = ftk if ftk else [k for k in z.keys() if k.startswith("cat_")]
        pr = np.mean([np.asarray(z[k]).ravel() for k in ck], axis=0)
        oof_ref_info = {"src": str(oof_ref), "family": "ft" if ftk else "cat",
                        "keys": ck, "oof_acc": round(float(((pr >= 0.5) == yv).mean()), 5)}
        np.savez(OUT / "oof.npz", **{k: z[k] for k in z.keys()})
        log(f"oof.npz de referencia copiado para o OUT ({oof_ref_info['oof_acc']} acc)")
    else:
        oof_ref_info = {"src": str(oof_ref), "oof_ref": "absent"}
        log(f"AVISO: OOF_REF ausente ({oof_ref}); o teste barato de correcao "
            f"ficara sem par por diretorio")

    res = {"seeds": ok_seeds, "ctx_per_seed": used, "tag": tag,
           "n_rows": int(len(sub)), "positive_rate": float(pred.mean()),
           "mean_prob": float(p.mean()), "oof_ref": oof_ref_info,
           "has_token": True, "used_gpu": True}
    (OUT / "final.json").write_text(json.dumps(res, indent=2) + "\n")
    log(f"submission.csv escrito: {len(sub)} linhas, pos={pred.mean():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
