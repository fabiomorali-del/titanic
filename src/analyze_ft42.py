"""Analisa a saida do kernel GPU `fabiomorali/spaceship-ft42-gpu`.

Uso:
    .venv/bin/python src/analyze_ft42.py /tmp/kft42out

Le `ft42_results.jsonl` (uma linha por fold), os `oof_<config>_s<seed>.npy` e
`test_<config>_s<seed>.npy`, e responde as perguntas que decidem se vale cota:

1. OOF por config (media das seeds) e por deck G.
2. Delta pareado por linha entre configs (mesma seed).
3. Gate da licao 366: delta OOF >= 0.002 **e** p<0.05 pareado contra o artefato
   (OOF 0.831128) nas MESMAS linhas.
4. Se passar, qual seria a expectativa de LB (OOF + gap medido -0.0067).

Nao submete nada. So' mede.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ARTIFACT_OOF = 0.831128
GAP_OOF_TO_LB = -0.0067  # medido em 15 submissoes (licao 369)
GATE_DELTA = 0.002
GATE_P = 0.05


def load_results(out: Path) -> list[dict]:
    f = out / "ft42_results.jsonl"
    if not f.exists():
        raise SystemExit(f"nao achei {f}")
    return [json.loads(line) for line in f.read_text().splitlines() if line.strip()]


def main(out: Path) -> int:
    rows = load_results(out)
    full = [r for r in rows if r.get("fold") == -1]
    folds = [r for r in rows if r.get("fold", -1) >= 0]

    print(f"registros: {len(rows)} ({len(folds)} folds, {len(full)} agregados)")
    if not folds:
        print("nenhum fold completou — kernel morreu antes do 1o resultado")
        return 1

    print("\n=== progresso por fold ===")
    df = pd.DataFrame(folds)
    if "secs" in df:
        print(f"  tempo total dos folds: {df['secs'].sum()/60:.1f} min")
    for cfg, g in df.groupby("config"):
        print(f"  {cfg:<9} {len(g)} folds | acc media {g['acc'].mean():.5f} "
              f"| G {g['acc_deckG'].mean():.4f} | fora {g['acc_notG'].mean():.4f}")

    print("\n=== OOF por config (agregado do kernel) ===")
    if full:
        for cfg, g in pd.DataFrame(full).groupby("config"):
            accs = g["acc"].to_numpy()
            sd = accs.std(ddof=1) if len(accs) > 1 else 0.0
            print(f"  {cfg:<9} nfeat={g['nfeat'].iloc[0]:>2} "
                  f"OOF {accs.mean():.6f} (sd {sd:.6f}) "
                  f"| G {g['acc_deckG'].mean():.4f} | fora {g['acc_notG'].mean():.4f}")

    # ---- le OOF por arquivo e compara com o artefato nas mesmas linhas ----
    tr = pd.read_csv("data/shared/train.csv")
    y = tr.Transported.astype(bool).to_numpy()
    art_path = Path("colab_job/colab_runs/public-stack4-ccby4/outputs/oof.npz")
    art = np.load(art_path)["ft_stack4_nested"] if art_path.exists() else None
    if art is None:
        print("\n(artefato nao encontrado; pulando pareado)")
        return 0
    art_ok = (art >= 0.5) == y

    print("\n=== pareado contra o artefato (mesmas linhas, folds group-disjoint) ===")
    best = None
    for f in sorted(out.glob("oof_*_s*.npy")):
        cfg = f.stem[len("oof_"):].rsplit("_s", 1)[0]
        oof = np.load(f)
        if np.isnan(oof).any():
            print(f"  {f.name}: OOF incompleto (NaN) — pulando")
            continue
        ok = (oof >= 0.5) == y
        acc = ok.mean()
        gain = int((ok & ~art_ok).sum())
        loss = int((~ok & art_ok).sum())
        p = stats.binomtest(gain, gain + loss, 0.5).pvalue if gain + loss else 1.0
        delta = acc - art_ok.mean()
        passes = delta >= GATE_DELTA and p < GATE_P
        print(f"  {f.name:<24} OOF {acc:.6f} delta {delta:+.6f} "
              f"ganha {gain} perde {loss} p={p:.4f} "
              f"{'PASSA' if passes else 'nao passa'}")
        if best is None or acc > best[1]:
            best = (f.name, acc, delta, p, passes)

    if best:
        name, acc, delta, p, passes = best
        print(f"\nmelhor: {name} OOF {acc:.6f} delta {delta:+.6f} p={p:.4f}")
        print(f"  expectativa de LB = OOF + gap = {acc + GAP_OOF_TO_LB:.5f} "
              f"(gap medido {GAP_OOF_TO_LB:+.4f})")
        print(f"  vs nosso LB 0.82604: "
              f"{'ACIMA' if acc + GAP_OOF_TO_LB > 0.82604 else 'ABAIXO'}")
        print(f"  vs artefato OOF {ARTIFACT_OOF:.6f}: "
              f"{'ACIMA' if acc > ARTIFACT_OOF else 'ABAIXO'}")
        if passes:
            print("\n  >>> PASSA o gate (delta>=0.002 e p<0.05): candidato a cota.")
        else:
            print("\n  >>> NAO passa o gate: nao gastar cota (licao 366).")
    return 0


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/kft42out")
    raise SystemExit(main(out_dir))
