#!/usr/bin/env python3
"""Estimador de acuracia SEM rotulo e SEM gastar cota de submissao.

    E[acc] = mean(max(p, 1-p))

Teoria: se as probabilidades sao calibradas, a acuracia esperada de um
classificador binario com threshold 0.5 e' exatamente E[max(p,1-p)].

Validacao neste projeto (licao 373):
  - artefato: E[acc]=0.827398 vs LB real 0.82604 -> erro +0.00136 (5.8 linhas)
  - 7 candidatos com LB conhecido: vies +0.00548, RMSE 0.00638 (27 linhas)
  - o vies CRESCE com a piora do modelo (sobreconfianca no teste)

Uso honesto:
  - BOM para detectar candidato CLARAMENTE pior (erro > 0.01 = 43 linhas)
  - RUIM para distinguir candidatos dentro de ~0.005 (ruido do estimador)
  - NUNCA usar como criterio de submissao sem a margem de 2*RMSE

Uso:
    .venv/bin/python scripts/estimate_acc.py prob.npy [prob2.npy ...]
    .venv/bin/python scripts/estimate_acc.py --members   # varre /tmp/sn/members
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import pandas as pd

REF_ART = 0.827398   # E[acc] do artefato 0.82604 (medido)
BIAS = 0.005484      # vies medio medido em 7 candidatos com LB conhecido
RMSE = 0.006384      # RMSE medido


def e_acc(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float).ravel()
    return float(np.maximum(p, 1.0 - p).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("probs", nargs="*", help="arquivos .npy/.csv com p(True)")
    ap.add_argument("--members", action="store_true",
                    help="varre /tmp/sn/members (13 membros x 5 seeds)")
    ap.add_argument("--ref", type=float, default=REF_ART,
                    help=f"E[acc] de referencia (default artefato {REF_ART})")
    ap.add_argument("--margin", type=float, default=2 * RMSE,
                    help=f"margem para 'aposta' (default 2*RMSE={2*RMSE:.5f})")
    a = ap.parse_args()

    rows: list[tuple[str, float, int]] = []
    if a.members:
        root = "/tmp/sn/members"
        if not os.path.isdir(root):
            print(f"sem {root}", file=sys.stderr); return 1
        for m in sorted(os.listdir(root)):
            ps = []
            for s in (42, 123, 2026, 7, 99):
                f = os.path.join(root, m, f"s{s}_test.csv")
                if os.path.exists(f):
                    ps.append(pd.read_csv(f)["p"].to_numpy())
            if ps:
                rows.append((m, e_acc(np.mean(ps, 0)), len(ps)))
    for f in a.probs:
        arr = np.load(f) if f.endswith(".npy") else pd.read_csv(f)["p"].to_numpy()
        rows.append((os.path.basename(f), e_acc(arr), 1))

    rows.sort(key=lambda r: -r[1])
    print(f"referencia (artefato) E[acc] = {a.ref:.6f}   margem = {a.margin:.5f}")
    print(f"{'candidato':<28}{'E[acc]':>10}{'vs_ref':>10}{'n':>4}{'leitura':>12}")
    for nm, e, n in rows:
        d = e - a.ref
        tag = "APOSTA" if d > a.margin else ("~" if d > 0 else "pior")
        print(f"{nm:<28}{e:>10.6f}{d:>+10.5f}{n:>4}{tag:>12}")
    print(f"\nAVISO: vies medido +{BIAS:.5f}, RMSE {RMSE:.5f} ({RMSE*4277:.0f} linhas).")
    print("       So' distingue diferencas > ~0.005. Nao substitui o LB para")
    print("       decidir submissao — so' evita gastar cota em candidato ruim.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
