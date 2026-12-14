"""Driver do sweep de FT: UMA config por subprocesso.

Por que existe
--------------
`tabpfn==10.3.0` carrega os pesos do v3.5 (~4 GB) e NAO os devolve ao
allocator entre configs. No mesmo processo, a 4a config em diante estoura com
TabPFNCUDAOutOfMemoryError mesmo reduzindo ctx para 4096 -- foi exatamente o
que aconteceu no run 20261212-221451-e2c881, que morreu em `n_est_ft_4_inf_8`
depois de medir base/n_est_all_8/n_est_all_4.

Cada config roda via `sweep_ft.py` com SWEEP_ONLY=<nome> num subprocesso novo,
entao o CUDA context e' destruido a cada vez. `sweep_ft.py` ja' retoma de
OUT/sweep_ft.json, entao os resultados acumulam no mesmo arquivo.

Uso (entry point do Colab):
    python sweep_all.py            # roda TODAS as configs
    python sweep_all.py --list     # so' mostra o plano
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("HERMES_COLAB_OUTPUT_DIR", HERE / "outputs"))
SWEEP = OUT / "sweep_ft.json"

# Ordem de ataque: primeiro as que atacam a nao-convergencia da loss
# (lr menor / mais epocas), depois as de capacidade, depois combinacoes.
# `base` e as duas n_est ja' estao medidas e sao puladas por retomada.
ORDER = [
    "lr_3e-6",
    "lr_3e-5",
    "epochs_60",
    "val_split_0.1",
    "val_split_0.3",
    "n_est_ft_4_inf_8",
    "n_est_8_epochs_60",
]


def done_configs() -> set[str]:
    if not SWEEP.exists():
        return set()
    try:
        d = json.loads(SWEEP.read_text())
    except Exception:
        return set()
    return {r["config"] for r in d.get("results", []) if r.get("ok")}


def show() -> None:
    d = done_configs()
    if not SWEEP.exists():
        print("nenhum resultado ainda")
        return
    data = json.loads(SWEEP.read_text())
    base = next((r["acc"] for r in data.get("results", [])
                 if r["config"] == "base" and r.get("ok")), None)
    print("\n=== resultados ate agora ===")
    for r in sorted(data.get("results", []),
                    key=lambda x: (x.get("acc") is None, -(x.get("acc") or 0))):
        if r.get("ok"):
            delta = ("" if base is None
                     else "  delta=%+.5f" % (r["acc"] - base))
            print("  %-22s acc=%.5f%s" % (r["config"], r["acc"], delta))
        else:
            print("  %-22s ERRO %s" % (r["config"], (r.get("error") or "")[:60]))


def main() -> int:
    if "--list" in sys.argv:
        done = done_configs()
        for n in ORDER:
            print(("  [x] " if n in done else "  [ ] ") + n)
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    print("configs a rodar: %d" % len([n for n in ORDER if n not in done_configs()]))
    for name in ORDER:
        if name in done_configs():
            print("[skip] %s ja medido" % name, flush=True)
            continue
        print("\n" + "=" * 70, flush=True)
        print("[driver] config %s (processo novo)" % name, flush=True)
        print("=" * 70, flush=True)
        env = {**os.environ, "SWEEP_ONLY": name,
               "HERMES_COLAB_OUTPUT_DIR": str(OUT)}
        rc = subprocess.call([sys.executable, str(HERE / "sweep_ft.py")],
                             env=env, cwd=str(HERE))
        if rc != 0:
            # NAO aborta: se uma config falhar (ex.: epochs_60 nao cabe na T4),
            # as outras ainda podem render. O erro fica registrado no json.
            print("[driver] %s saiu com rc=%d, seguindo" % (name, rc), flush=True)
        show()

    show()
    print("\n=== FIM ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
