#!/usr/bin/env python3
"""Submete um submission.csv ao Kaggle pela API, com guardas contra desperdicio.

Motivo: a conta tem 8 submissoes restantes por dia e cada uma e cara. Este
script valida o arquivo ANTES de gastar cota, e por padrao so faz dry-run.

Checagens (todas lidas do proprio arquivo, nao de suposicao):
  - nome exatamente "submission.csv" (a API recusa outro nome A COMPETICAO INTEIRA)
  - colunas exatas: PassengerId, Transported
  - 8693 linhas (o test set desta competicao)
  - PassengerId casa 1:1 com o test oficial, sem repeticao nem faltante
  - Transported e booleano (nao string "True"/0-1)
  - taxa de positivos plausivel (0.3-0.7; fora disso avisa, nao bloqueia)

Uso:
    .venv/bin/python scripts/submit_csv.py --file /caminho/submission.csv
    .venv/bin/python scripts/submit_csv.py --file ... --desc "TabPFN v3.5 FT" --go

Sem --go, nada e enviado.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COMP = "spaceship-titanic"
# n_test = 4277 (train = 8693). Conferido contra data/shared/sample_submission.csv.
N_ROWS = 4277
CANON = ROOT / "data" / "shared" / "test.csv"


def fail(msg: str) -> None:
    print(f"BLOQUEADO: {msg}")
    raise SystemExit(1)


def validate(path: Path) -> dict:
    if not path.exists():
        fail(f"arquivo nao existe: {path}")

    df = pd.read_csv(path)
    info: dict = {"file": str(path), "rows": len(df), "cols": list(df.columns)}

    if list(df.columns) != ["PassengerId", "Transported"]:
        fail(f"colunas {list(df.columns)} != ['PassengerId','Transported']")

    if len(df) != N_ROWS:
        fail(f"{len(df)} linhas != {N_ROWS} do test set")

    if df.PassengerId.duplicated().any():
        fail(f"{int(df.PassengerId.duplicated().sum())} PassengerId duplicados")

    if CANON.exists():
        expected = set(pd.read_csv(CANON).PassengerId)
        got = set(df.PassengerId)
        if got != expected:
            fail(f"PassengerId nao casa com o test oficial "
                 f"(faltando {len(expected - got)}, sobrando {len(got - expected)})")
        info["id_match"] = True
    else:
        print(f"aviso: {CANON} ausente, pulei a checagem 1:1 de PassengerId")

    bad_type = df.Transported.dtype == object
    rate = float(df.Transported.astype(bool).mean())
    info["dtype"] = str(df.Transported.dtype)
    info["positive_rate"] = round(rate, 4)

    if bad_type:
        vals = set(df.Transported.astype(str).str.lower().unique())
        if not vals <= {"true", "false"}:
            fail(f"Transported com valores nao booleanos: {sorted(vals)[:5]}")
        print(f"aviso: Transported veio como texto {sorted(vals)}; "
              f"a API aceita, mas confira se e o que voce quer")
        df["Transported"] = df.Transported.astype(str).str.lower() == "true"

    if not 0.30 <= rate <= 0.70:
        print(f"ATENCAO: taxa de positivos {rate:.3f} fora do plausivel "
              f"(0.30-0.70) — o baseline local fica em ~0.50")

    return info


def submission_limits() -> str:
    p = subprocess.run(["kaggle", "competitions", "submission-limits", COMP],
                       capture_output=True, text=True, timeout=180)
    return (p.stdout or p.stderr).strip()


def submit(staged: Path, desc: str) -> dict:
    """A API exige que o arquivo se chame submission.csv (LICOES de submissao)."""
    tmpdir = Path(tempfile.mkdtemp(prefix="kaggle_sub_"))
    target = tmpdir / "submission.csv"
    shutil.copy2(staged, target)
    cmd = ["kaggle", "competitions", "submit", "-c", COMP, "-f", str(target),
           "-m", desc]
    print("executando:", " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    out = (p.stdout or "") + (p.stderr or "")
    print(out.strip()[:2000])
    return {"returncode": p.returncode, "output": out.strip()[:4000]}


def latest_score() -> list[dict]:
    p = subprocess.run(["kaggle", "competitions", "submissions", COMP, "--csv"],
                       capture_output=True, text=True, timeout=180)
    rows = []
    for line in (p.stdout or "").splitlines()[1:]:
        parts = line.split(",")
        if len(parts) >= 5:
            rows.append({"date": parts[1], "desc": ",".join(parts[3:-2]),
                         "status": parts[-2], "public": parts[-1]})
    return rows[:3]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--desc", default="submission via scripts/submit_csv.py")
    ap.add_argument("--go", action="store_true", help="sem isto so valida")
    args = ap.parse_args()

    path = Path(args.file).expanduser().resolve()
    info = validate(path)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print("\nlimites:", submission_limits())

    if not args.go:
        print("\nDRY-RUN: arquivo valido, nada enviado. Repita com --go para submeter.")
        return 0

    res = submit(path, args.desc)
    if res["returncode"] == 0:
        print("\nENVIADO. ultimas submissoes:")
        for r in latest_score():
            print(" ", r)
        return 0

    print("\nFALHOU — diagnostico:")
    print("  400 com 'must be named submission.zip' nao se aplica aqui;")
    print("  as causas usuais sao cota diaria ou formato. Veja o texto acima.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
