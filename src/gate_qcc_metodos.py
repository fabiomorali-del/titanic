"""Reavalia o veredito 'FT entra' com os gates da biblioteca QCC.

Motivo: o veredito pareado (p=0.0400) foi calculado SEM correcao de
multiplicidade. A biblioteca QCC (fabiomorali-del/biblioteca) tem dois metodos
que se aplicam exatamente aqui:
  - methods/mcnemar-exact-gate.md      -> teste exato, nao chi2
  - methods/multiplicity-gate.md       -> Sidak sobre a familia de testes
  - methods/pilot-blind-confirm.md     -> piloto nunca decide; confirmacao cega
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest

Z = dict(np.load("colab_job/colab_runs/20261212-170055-7a3a26/outputs/oof.npz"))
y = Z["y"].astype(int)
N = len(y)

prints = print


def mcnemar(a: np.ndarray, b: np.ndarray, tag: str) -> tuple[int, int, float]:
    ok_a = (a > 0.5).astype(int) == y
    ok_b = (b > 0.5).astype(int) == y
    n01 = int((~ok_b & ok_a).sum())   # a conserta, b erra
    n10 = int((ok_b & ~ok_a).sum())   # a estraga, b acerta
    d = n01 + n10
    p = binomtest(n01, d, 0.5).pvalue if d else 1.0
    prints(f"  {tag:<28} n01={n01:>4} n10={n10:>4} delta={((n01-n10)/N):+.5f} "
           f"p_exato={p:.3g}")
    return n01, n10, p


prints("=" * 78)
prints("GATE PAREADO EXATO (McNemar exato, nao chi2) - seed por seed")
prints("=" * 78)
ps = {}
for s in ("42", "7", "2024"):
    _, _, ps[s] = mcnemar(Z[f"ft_{s}"], Z[f"cat_{s}"], f"FT s{s} vs Cat s{s}")

# ensemble logit vs melhor single
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def expit(z):
    return 1 / (1 + np.exp(-z))


ens = expit(np.mean([logit(Z[f"ft_{s}"]) for s in ("42", "7", "2024")], axis=0))
prints()
mcnemar(ens, Z["ft_42"], "FT ensemble vs FT s42")

prints("\n" + "=" * 78)
prints("MULTIPLICITY GATE (Sidak) - quantas hipoteses contra o mesmo incumbente")
prints("=" * 78)

FAMILIA = [
    "blend GBDT x GBDT", "blend nested", "logistica+splines", "GroupKFold",
    "pooling hierarquico", "decodificacao de grupo", "transducao coorte (4 form.)",
    "Mitra", "TabICL", "TabPFN zero-shot", "PID", "NAME", "PID+NAME",
    "24 grupos de features", "canal de grupo (spec a/b/c)", "kNN ortogonal",
    "adversarial validation", "features para TFM", "CLR dos gastos",
    "Cabin hierarquica", "fine-tune FT", "ensemble de seeds FT",
    "blend Cat x FT", "self-training (nao rodado)",
]
K = len(FAMILIA)
prints(f"  familia contada: N = {K} experimentos contra o mesmo incumbente")
prints(f"  alpha=0.05, Sidak: t = 1-(1-alpha)^(1/N)")
prints(f"\n  {'N':>5} {'limiar t':>12}   p=0.0400 passa?")
for n in (1, 2, 3, 5, 8, 10, 14, 20, 24, 30, 40):
    t = 1 - (1 - 0.05) ** (1.0 / n)
    prints(f"  {n:>5} {t:>12.6f}   {'SIM' if 0.04 <= t else 'NAO'}")

t_K = 1 - (1 - 0.05) ** (1.0 / K)
prints(f"\n  limiar corrigido com N={K}: {t_K:.6f}")
prints(f"  p do veredito FT reportado: 0.040018")

prints("\n" + "=" * 78)
prints("VEREDITO")
prints("=" * 78)
print_p = 0.040018
if print_p <= t_K:
    prints(f"  FT SOBREVIVE: p={print_p:.4f} <= t={t_K:.4f}")
else:
    prints(f"  FT NAO sobrevive: p={print_p:.4f} > t={t_K:.4f}")
    prints("  Veredito correto pela regra da biblioteca: DADOS INSUFICIENTES.")
    prints(f"  Para p passar com N={K} seria preciso p <= {t_K:.4f}")

# quanto do efeito sobra depois de descontar o melhor caso
prints("\n  NOTA: mesmo sobrevivendo, o efeito e +0.0122 (+0.0073 a +0.0171).")
prints("  Contra os +0.1137 necessarios para 0.94, isso e 10.8% do caminho.")
