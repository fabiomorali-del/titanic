#!/usr/bin/env python3
"""Prova que o dedup por conteudo do submit_csv.py realmente dispara.

Motivo (LICOES #86): a primeira versao do dedup remoto contava `checked: 0`
porque lia o arquivo errado (`.raw`, nao `submission.csv`) e passava adiante
como se nao houvesse duplicata. Zero por falha de I/O e zero por ausencia de
duplicata sao indistinguiveis no output. Este teste exige que o dedup ACHE algo
num caso positivo real antes de confiar no zero.

Casos:
  POSITIVO  um submission.csv que ja esta no LB tem que ser reconhecido pelo hash
            remoto (checked > 0 e already_on_kaggle preenchido);
  ROUNDTRIP o `<ref>.raw` baixado tem que ter sha256 igual ao arquivo local —
            e o que liga "hash local" a "hash remoto";
  NEGATIVO  um CSV alterado (um rotulo trocado) NAO pode casar com nenhum hash
            remoto.

Uso (somente leitura, nao consome cota, nao envia nada):
    .venv/bin/python scripts/test_dedup.py [submission.csv]
"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUB = (ROOT / "colab_job/colab_runs/20261212-204702-2eaa80"
               / "outputs/submission.csv")


def load_sc():
    spec = importlib.util.spec_from_file_location(
        "submit_csv", ROOT / "scripts/submit_csv.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"nao consegui carregar {ROOT / 'scripts/submit_csv.py'}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    sc = load_sc()
    sub = Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else DEFAULT_SUB
    if not sub.exists():
        print(f"FALHOU: nao existe {sub}")
        return 1
    digest = sc.file_hash(sub)
    print(f"arquivo: {sub}\nsha256 : {digest}")

    fails = []
    known = sc.remote_submitted_hashes()
    print(f"\n[POSITIVO] hashes remotos lidos: {len(known)}")
    if not known:
        fails.append("POSITIVO: nenhum hash remoto lido (I/O falhou ou CLI mudou "
                     "de assinatura) — o dedup nunca bloquearia nada")
    elif digest not in known:
        fails.append(f"POSITIVO: {digest[:12]} nao esta entre os {len(known)} "
                     f"hashes remotos; esperado ref conhecido para este arquivo")
    else:
        print(f"OK — reconhecido como ref {known[digest]}")

    print("\n[ROUNDTRIP] hash local == hash do <ref>.raw baixado do Kaggle")
    if digest in known:
        ref = known[digest]
        with tempfile.TemporaryDirectory(prefix="dedup_rt_") as td:
            import subprocess
            subprocess.run(["kaggle", "competitions", "submission-download",
                            ref, "-p", td, "-q"], capture_output=True, timeout=180)
            raw = Path(td) / f"{ref}.raw"
            if not raw.exists():
                fails.append(f"ROUNDTRIP: download de {ref} nao criou {raw.name}")
            elif sc.file_hash(raw) != digest:
                fails.append(f"ROUNDTRIP: sha do {raw.name} != sha local")
            else:
                print(f"OK — {raw.name} byte-identico")

    print("\n[NEGATIVO] um rotulo trocado NAO pode casar com hash remoto")
    with tempfile.TemporaryDirectory(prefix="dedup_neg_") as td:
        df = pd.read_csv(sub)
        df.loc[0, "Transported"] = not bool(df.loc[0, "Transported"])
        alt = Path(td) / "submission.csv"
        df.to_csv(alt, index=False)
        alt_h = sc.file_hash(alt)
        print(f"sha alterado: {alt_h}")
        if alt_h == digest:
            fails.append("NEGATIVO: alterar um rotulo nao mudou o hash (?!).")
        elif alt_h in known:
            fails.append(f"NEGATIVO: hash alterado casou com ref {known[alt_h]} "
                         f"— dedup com falso positivo")
        else:
            print("OK — nao casa com nenhum ref (dedup nao e cego)")

    print()
    if fails:
        for f in fails:
            print("FALHOU:", f)
        return 1
    print("TODOS OS CASOS PASSARAM (positivo, roundtrip, negativo)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
