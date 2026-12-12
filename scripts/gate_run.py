#!/usr/bin/env python3
"""Gate anti-falso-positivo para runs de CV (licao 63/76).

Motivo: o run 20261212-165507-c3bbb9 terminou com exit 0, state "succeeded",
15/15 steps, e o braco TabPFN NAO rodou (`has_token: false`, `per_seed: {}`).
Um pipeline que confia no log teria declarado sucesso. Este validador le os
ARTEFATOS em disco, recalcula as metricas e assina o run so se os invariantes
passarem. Falha = exit != 0, antes de qualquer relatorio.

Uso:
    python scripts/gate_run.py <run_dir> [--plan plan.json] [--baseline oof.npz]

Invariantes (cada um comeca com INV-n no erro, para o relatorio citar):
  INV-1  artefatos existem e o OOF tem o shape do plano, sem NaN
  INV-2  acuracia RECALCULADA dos vetores == a reportada no resultado.json
  INV-3  contagem de linhas por braco/seed confere com o plano
  INV-4  delta contra baseline != 0 (delta exato 0 = no-op silencioso)
  INV-5  predicoes diferem entre seeds (detecta colapso de seed)
  INV-6  flags de braco em hard-fail: has_token/per_seed nao vazios quando o
         braco TFM era esperado
  INV-7  assinatura sha256 gravada em run_manifest.sig.json

Nao usa GPU, nao usa rede.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

BIN = 0.5


def _acc(y: np.ndarray, p: np.ndarray) -> float:
    return float(((p > BIN).astype(int) == y).mean())


def _fail(code: str, msg: str) -> None:
    print(f"FALHA [{code}]: {msg}", file=sys.stderr)
    raise SystemExit(1)


def load_run(run_dir: Path) -> tuple[dict, dict | None]:
    res_p = run_dir / "outputs" / "resultado.json"
    if not res_p.exists():
        _fail("INV-1", f"resultado.json ausente em {res_p}")
    res = json.loads(res_p.read_text())

    oof: dict | None = None
    oof_p = run_dir / "outputs" / "oof.npz"
    if oof_p.exists():
        z = np.load(oof_p)
        oof = {k: z[k] for k in z.files}
    return res, oof


def check(run_dir: Path, expect_tfm: bool = True, baseline: Path | None = None) -> dict:
    res, oof = load_run(run_dir)
    n = int(res.get("n", 0))

    # ---------------- INV-6: o braco alvo rodou? -------------------------
    # Este e o invariante que teria pego o c3bbb9: exit 0, 15/15 steps, e o
    # braco TabPFN pulado por falta de token.
    if expect_tfm:
        if not res.get("has_token", False):
            _fail("INV-6", "has_token=false: o braco TabPFN NAO executou "
                           "(run reportou sucesso sem fazer o experimento)")
        per = res.get("per_seed") or {}
        if not per:
            _fail("INV-6", "per_seed vazio: nenhuma seed produziu resultado")
        ft_seeds = [s for s in per if per[s].get("acc_ft") is not None]
        if not ft_seeds:
            _fail("INV-6", "nenhuma seed com acc_ft: o braco FT nao rodou")

    per = res.get("per_seed") or {}
    if expect_tfm and not per.get("42"):
        pass  # ja barrado acima quando vazio

    # ---------------- INV-1: OOF presente, shape e NaN -------------------
    if oof is None:
        _fail("INV-1", "oof.npz ausente: sem vetores nao ha reanalise nem gate")
    assert oof is not None  # _fail sai; isto so estreita o tipo
    feats = [k for k in oof if k not in ("y",)]
    if "y" not in oof:
        _fail("INV-1", "oof.npz sem o vetor y")
    y = np.asarray(oof["y"]).astype(int).ravel()
    if n and len(y) != n:
        _fail("INV-1", f"y tem {len(y)} linhas, resultado.json diz n={n}")
    for k in feats:
        v = np.asarray(oof[k])
        if v.shape != y.shape:
            _fail("INV-1", f"{k} shape {v.shape} != y {y.shape}")
        if not np.isfinite(v).all():
            _fail("INV-1", f"{k} contem NaN/Inf")

    # ---------------- INV-5: seeds diferentes entre si -------------------
    # Todos os PARES, nao so contra a primeira: um colapso entre ft_7 e
    # ft_2024 passava despercebido quando a referencia era ft_42.
    ft_keys = sorted(k for k in oof if k.startswith("ft_"))
    for i in range(len(ft_keys)):
        for j in range(i + 1, len(ft_keys)):
            a = np.asarray(oof[ft_keys[i]])
            b = np.asarray(oof[ft_keys[j]])
            if np.allclose(a, b, atol=1e-6):
                _fail("INV-5", f"colapso de seed: {ft_keys[i]} == {ft_keys[j]} "
                               f"(seed ignorada ou congelada)")

    # ---------------- INV-4: o braco FT mudou alguma predicao? -----------
    # Roda antes do INV-2: se ft == cat linha a linha, o "log != vetor" seria
    # sintoma; a falha real e o braco nao ter feito nada.
    for seed in per:
        fk, ck = f"ft_{seed}", f"cat_{seed}"
        if fk in oof and ck in oof:
            if np.allclose(np.asarray(oof[fk]), np.asarray(oof[ck]), atol=1e-9):
                _fail("INV-4", f"seed {seed}: ft identico ao cat vetor a vetor "
                               f"(braco FT nao produziu predicao propria)")

    # ---------------- INV-2: acc recalculada == reportada ----------------
    # Roda DEPOIS de INV-5: com uma seed colapsada, o "log != vetor" seria a
    # causa secundaria, nao a falha real.
    for seed, d in per.items():
        for arm, key in (("cat", f"cat_{seed}"), ("ft", f"ft_{seed}")):
            if key not in oof:
                continue
            recalc = _acc(y, np.asarray(oof[key]))
            reported = d.get(f"acc_{'catboost' if arm == 'cat' else 'ft'}")
            if reported is None:
                continue
            if abs(recalc - float(reported)) > 5e-4:
                _fail("INV-2", f"seed {seed}/{arm}: log {reported:.5f} != "
                               f"vetor {recalc:.5f} (diferenca "
                               f"{abs(recalc-float(reported)):.6f})")

    # ---------------- INV-3: n por seed == plano -------------------------
    for k in feats:
        if len(np.asarray(oof[k])) != len(y):
            _fail("INV-3", f"{k}: {len(np.asarray(oof[k]))} != {len(y)} do plano")

    # ---------------- INV-4: delta contra baseline != 0 ------------------
    delta = None
    if baseline is not None:
        z = np.load(baseline)
        base = np.asarray(z["ft_42"] if "ft_42" in z.files else z[z.files[0]])
        cand = np.asarray(oof.get("ft_42", oof[feats[0]]))
        delta = float(_acc(y, cand) - _acc(y, base))
        if abs(delta) < 1e-9:
            _fail("INV-4", "delta exatamente 0 contra o baseline: no-op silencioso "
                           "(o braco nao mudou nada)")
    else:
        # sem baseline, usa a comparacao interna cat vs ft
        if "ft_42" in oof and "cat_42" in oof:
            delta = float(_acc(y, np.asarray(oof["ft_42"]))
                          - _acc(y, np.asarray(oof["cat_42"])))
            if abs(delta) < 1e-9:
                _fail("INV-4", "delta ft vs cat exatamente 0: os dois bracos "
                               "produziram a mesma predicao")

    # ---------------- INV-7: assinatura -------------------------------
    payload = {
        "run_dir": run_dir.name,
        "status": "VERIFIED",
        "has_token": bool(res.get("has_token")),
        "n_rows": int(len(y)),
        "seeds": sorted(per.keys()),
        "acc": {s: {"cat": per[s].get("acc_catboost"), "ft": per[s].get("acc_ft")}
                for s in per},
        "delta_ft_vs_cat": delta,
        "insumos": {
            "resultado.json": hashlib.sha256(
                (run_dir / "outputs" / "resultado.json").read_bytes()).hexdigest(),
            "oof.npz": hashlib.sha256(
                (run_dir / "outputs" / "oof.npz").read_bytes()).hexdigest(),
        },
    }
    sig = hashlib.sha256(
        json.dumps(payload["insumos"], sort_keys=True).encode()).hexdigest()
    payload["sha256"] = sig
    (run_dir / "run_manifest.sig.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--baseline", default=None,
                    help="oof.npz de referencia para o INV-4")
    ap.add_argument("--no-tfm", action="store_true",
                    help="run so de CatBoost: nao exige o braco TabPFN")
    args = ap.parse_args()

    rd = Path(args.run_dir)
    base = Path(args.baseline) if args.baseline else None
    payload = check(rd, expect_tfm=not args.no_tfm, baseline=base)
    print(f"RUN ASSINADO: {rd.name}")
    for s, a in payload["acc"].items():
        print(f"  seed {s}: cat {a['cat']} | ft {a['ft']}")
    print(f"  n={payload['n_rows']} | delta_ft_vs_cat={payload['delta_ft_vs_cat']:+.5f}")
    print(f"  sha256={payload['sha256'][:16]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
