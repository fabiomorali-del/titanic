#!/usr/bin/env python3
"""Vigia autonomo da GPU do Kaggle para o eixo D (fine-tune TabPFN v3.5).

Contexto: a conta tem cota "Maximum batch GPU session count of 2" e outro
projeto ocupa as duas vagas. O kernel ja esta validado em CPU; falta so uma
execucao com enable_gpu=true.

Este vigia nao so espera: quando conseguir o push, ele acompanha ate o fim,
baixa oof.npz / resultado.json / submission.csv / log, escreve um resumo e
grava o estado em reports/kaggle_gpu/WATCH_STATUS.json para inspecao externa.

Uso:
    .venv/bin/python scripts/watch_gpu_kernel.py [--max-hours 48]

Saida: 0 = rodou e completou; 2 = rodou e deu ERROR (log salvo); 3 = prazo
esgotado sem vaga; 4 = abortado por outro motivo.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL_DIR = ROOT / "kernels" / "tabpfn-ft"
SLUG = "fabiomorali/spaceship-tabpfn-v35-finetune"
OUT = ROOT / "reports" / "kaggle_gpu"
STATUS = OUT / "WATCH_STATUS.json"

POLL_PUSH_S = 300      # 5 min entre tentativas de push
POLL_RUN_S = 120       # 2 min entre checagens de status
RUN_TIMEOUT_S = 4 * 3600


def now() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def sh(cmd: list[str], timeout: int = 300) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "timeout"


def write_status(**kw) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prev = {}
    if STATUS.exists():
        try:
            prev = json.loads(STATUS.read_text())
        except json.JSONDecodeError:
            prev = {}
    prev.update(kw, updated_at=now())
    STATUS.write_text(json.dumps(prev, indent=2, ensure_ascii=False) + "\n")


def note(msg: str) -> None:
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "watch.log").open("a") as fh:
        fh.write(line + "\n")


def ensure_gpu_metadata() -> None:
    meta_path = KERNEL_DIR / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text())
    if not meta.get("enable_gpu"):
        meta["enable_gpu"] = True
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        note("metadata: enable_gpu ligado")


def attempt_push() -> tuple[bool, str]:
    code, out = sh(["kaggle", "kernels", "push", "-p", str(KERNEL_DIR)])
    txt = "\n".join(l for l in out.splitlines() if "does not resolve" not in l)
    if "successfully pushed" in txt.lower():
        return True, txt.strip()
    return False, txt.strip().splitlines()[-1] if txt.strip() else f"exit {code}"


def wait_for_run() -> str:
    """Acompanha o kernel ate COMPLETE/ERROR. Devolve o status final."""
    t0 = time.time()
    while time.time() - t0 < RUN_TIMEOUT_S:
        _, out = sh(["kaggle", "kernels", "status", SLUG])
        st = out.strip().splitlines()[-1] if out.strip() else ""
        if "COMPLETE" in st:
            return "COMPLETE"
        if "ERROR" in st:
            return "ERROR"
        if "CANCEL" in st:
            return "CANCEL"
        note(f"  ... {st.split('status')[-1].strip() or st}")
        time.sleep(POLL_RUN_S)
    return "TIMEOUT"


def collect_outputs() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    dl = OUT / "output"
    if dl.exists():
        for p in dl.glob("*"):
            p.unlink()
    code, out = sh(["kaggle", "kernels", "output", SLUG, "-p", str(dl)], timeout=900)
    note(f"download exit={code}")

    report: dict[str, object] = {"downloaded": sorted(p.name for p in dl.glob("*"))}

    res = dl / "resultado.json"
    if res.exists():
        try:
            data = json.loads(res.read_text())
            report["resultado"] = data
            report["verdict_ft"] = data.get("verdict_ft")
            report["verdict_blend"] = data.get("verdict_blend")
            report["paired_ft"] = data.get("paired_ft")
            report["per_seed"] = data.get("per_seed")
        except json.JSONDecodeError:
            report["resultado_error"] = "json invalido"

    log = dl / "spaceship-tabpfn-v35-finetune.log"
    if log.exists():
        raw = log.read_text()
        # o log do Kaggle vem como linhas de JSON; reconstroi o texto
        chunks = []
        for line in raw.replace("},{", "}\n{").splitlines():
            line = line.strip().rstrip(",").lstrip("[")
            if not line:
                continue
            try:
                chunks.append(json.loads(line).get("data", ""))
            except json.JSONDecodeError:
                continue
        text = "".join(chunks)
        (OUT / "kernel_plain.log").write_text(text)
        report["log_tail"] = text[-3000:]

    (OUT / "COLLECTED.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-hours", type=float, default=48.0)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    ensure_gpu_metadata()
    write_status(state="watching", started_at=now(), attempts=0)
    note(f"vigia iniciado (prazo {args.max_hours:.0f} h)")

    deadline = time.time() + args.max_hours * 3600
    attempt = 0
    while time.time() < deadline:
        attempt += 1
        ok, msg = attempt_push()
        write_status(attempts=attempt, last_message=msg)
        if ok:
            note(f"PUSH OK na tentativa {attempt}: {msg}")
            write_status(state="pushed", pushed_at=now(), push_version=msg)
            final = wait_for_run()
            note(f"execucao terminou com {final}")
            report = collect_outputs()
            write_status(state=final.lower(), finished_at=now(),
                         verdict_ft=report.get("verdict_ft"),
                         verdict_blend=report.get("verdict_blend"))
            if final == "COMPLETE":
                note("RESULTADO PRONTO em reports/kaggle_gpu/")
                return 0
            note(f"execucao {final}; log em reports/kaggle_gpu/")
            return 2
        note(f"[{attempt}] sem vaga: {msg}")
        time.sleep(POLL_PUSH_S)

    note("prazo esgotado sem vaga de GPU")
    write_status(state="deadline")
    return 3


if __name__ == "__main__":
    sys.exit(main())
