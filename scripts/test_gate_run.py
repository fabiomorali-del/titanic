#!/usr/bin/env python3
"""Prova que cada invariante do gate dispara, injetando defeitos num run valido.

Um gate nao testado e um gate que nao existe. Este script pega um run sabido
bom, corrompe um aspecto por vez e exige exit 1 com o codigo INV correto.
Se algum caso passar (exit 0), o gate tem buraco.

Uso:
    .venv/bin/python scripts/test_gate_run.py [run_dir_valido]
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "colab_job/colab_runs/20261212-170055-7a3a26"
TMP = Path("/tmp/gate_selftest")


def rd(d: Path) -> dict:
    return dict(np.load(d / "outputs" / "oof.npz"))


def wr(d: Path, z: dict) -> None:
    np.savez(d / "outputs" / "oof.npz", **z)


# --- mutacoes, uma por invariante -----------------------------------------
def m_ok(d: Path) -> None:
    return None


def m_inv1_nan(d: Path) -> None:
    z = rd(d)
    a = z["ft_42"].copy()
    a[0] = np.nan
    z["ft_42"] = a
    wr(d, z)


def m_inv1_missing(d: Path) -> None:
    (d / "outputs" / "oof.npz").unlink()


def m_inv2_log(d: Path) -> None:
    p = d / "outputs" / "resultado.json"
    j = json.loads(p.read_text())
    j["per_seed"]["42"]["acc_ft"] = 0.95
    p.write_text(json.dumps(j))


def m_inv4_ft_eq_cat(d: Path) -> None:
    z = rd(d)
    for s in ("42", "7", "2024"):
        z[f"ft_{s}"] = z[f"cat_{s}"]
    wr(d, z)


def m_inv5_collapse(d: Path) -> None:
    """Colapsa duas seeds que NAO sao a de referencia (ft_7 == ft_2024)."""
    z = rd(d)
    z["ft_2024"] = z["ft_7"]
    wr(d, z)


def m_inv6_no_token(d: Path) -> None:
    p = d / "outputs" / "resultado.json"
    j = json.loads(p.read_text())
    j["has_token"] = False
    p.write_text(json.dumps(j))


def m_inv6_empty_seeds(d: Path) -> None:
    p = d / "outputs" / "resultado.json"
    j = json.loads(p.read_text())
    j["per_seed"] = {}
    p.write_text(json.dumps(j))


CASES = [
    ("valido", m_ok, 0, None),
    ("INV-1 NaN no vetor", m_inv1_nan, 1, "INV-1"),
    ("INV-1 oof.npz ausente", m_inv1_missing, 1, "INV-1"),
    ("INV-2 log != vetor", m_inv2_log, 1, "INV-2"),
    ("INV-4 ft identico ao cat", m_inv4_ft_eq_cat, 1, "INV-4"),
    ("INV-5 colapso ft_7==ft_2024", m_inv5_collapse, 1, "INV-5"),
    ("INV-6 has_token false", m_inv6_no_token, 1, "INV-6"),
    ("INV-6 per_seed vazio", m_inv6_empty_seeds, 1, "INV-6"),
]


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUN
    if not src.exists():
        print(f"run de referencia nao existe: {src}", file=sys.stderr)
        return 2
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)

    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
           "PYTHONPATH": "", "PYTHONHOME": ""}
    falhas = 0
    print(f"{'caso':<30} {'exit':<5} {'esperado':<9} invariante")
    print("-" * 88)
    for nome, mut, want_rc, want_inv in CASES:
        d = TMP / nome.replace(" ", "_").replace("/", "_")
        shutil.copytree(src, d)
        (d / "run_manifest.sig.json").unlink(missing_ok=True)
        mut(d)
        r = subprocess.run([str(ROOT / ".venv/bin/python"),
                            str(ROOT / "scripts/gate_run.py"), str(d)],
                           capture_output=True, text=True, env=env)
        out = (r.stderr or r.stdout).strip().splitlines()
        first = out[0] if out else ""
        ok = r.returncode == want_rc
        if want_inv:
            ok = ok and f"[{want_inv}]" in first
        if not ok:
            falhas += 1
        marca = "ok " if ok else "RUIM"
        print(f"{nome:<30} {r.returncode:<5} {str(want_rc):<9} {marca} {first[:52]}")

    print("-" * 88)
    if falhas:
        print(f"{falhas} caso(s) FALHARAM: o gate tem buraco")
        return 1
    print(f"todos os {len(CASES)} casos passaram")
    return 0


if __name__ == "__main__":
    sys.exit(main())
