"""Decomposicao do erro: o que exatamente 0.94 teria de resolver."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit, expit

ROOT = Path("/media/fabio/NVME Dados/Projetos/titanic")
TR = pd.read_csv(ROOT / "data/shared/train.csv")
y = np.asarray(TR.Transported.astype(int))
st = json.loads((ROOT / "colab_job/colab_runs/20261212-170055-7a3a26/outputs/state.json").read_text())

def blend(prefix, seeds):
    z = np.mean([logit(np.clip(np.array(st[prefix][s]), 1e-6, 1 - 1e-6)) for s in seeds], 0)
    return expit(z)

p_ft = blend("ft", ["ft_42", "ft_7", "ft_2024"])
p_cat = blend("cat", ["cat_42", "cat_7", "cat_2024"])
n = len(y)
N_TEST = 4277

print(f"OOF FT(3 seeds) acc {((p_ft>0.5)==y).mean():.5f}   "
      f"CAT(3 seeds) {((p_cat>0.5)==y).mean():.5f}")

conf = np.maximum(p_ft, 1 - p_ft)
err = (p_ft > 0.5).astype(int) != y

REG = [("confiante  conf>=0.90", conf >= 0.90),
       ("media     0.70-0.90 ", (conf >= 0.70) & (conf < 0.90)),
       ("ambigua   conf<0.70  ", conf < 0.70)]

print(f"\n{'regiao':<22} {'n':>6} {'%total':>7} {'erros':>7} {'%erros':>7} {'erro%':>7}")
tot = err.sum()
for name, m in REG:
    e = err[m].sum()
    print(f"{name:<22} {int(m.sum()):>6} {m.mean()*100:>7.1f} "
          f"{int(e):>7} {e/tot*100:>7.1f} {err[m].mean()*100:>7.1f}")
print(f"{'TOTAL':<22} {n:>6} {100.0:>7.1f} {int(tot):>7} {100.0:>7.1f} {tot/n*100:>7.1f}")

print("\n" + "="*70)
print("O QUE 0.94 EXIGIRIA NO TESTE (4277 linhas)")
print("="*70)
# projeta as proporcoes do OOF no teste
for alvo in (0.86, 0.90, 0.94):
    errs_permitidos = (1 - alvo) * N_TEST
    print(f"\n  alvo {alvo:.2f}: pode errar {errs_permitidos:.0f} linhas de {N_TEST}")
    # erro atual por regiao, escalado
    for name, m in REG:
        n_t = m.mean() * N_TEST
        e_t = err[m].mean() * n_t
        print(f"    {name.strip():<24} n~{n_t:6.0f}  erros esperados~{e_t:6.1f}")
    tot_esp = sum(err[m].mean() * m.mean() * N_TEST for _, m in REG)
    print(f"    {'TOTAL esperado hoje':<24} erros~{tot_esp:.1f} "
          f"-> score {1-tot_esp/N_TEST:.5f}")
    corte = tot_esp - errs_permitidos
    print(f"    precisa eliminar {corte:.0f} erros "
          f"({corte/tot_esp*100:.1f}% de todos os erros)")

print("\n" + "="*70)
print("ATENCAO: a massa ambigua concentra o erro")
print("="*70)
amb = conf < 0.70
print(f"  massa ambigua: {amb.mean()*100:.1f}% das linhas, "
      f"{err[amb].sum()/tot*100:.1f}% dos erros")
print(f"  erro medio nela: {err[amb].mean()*100:.1f}%")
print(f"  prob media nela: {p_ft[amb].mean():.4f} (caos genuino: ~0.52)")

# orcamento: quanto erro sobra para a massa ambigua em cada alvo
e_conf = err[conf >= 0.90].sum() * N_TEST / n
e_med = err[(conf >= 0.70) & (conf < 0.90)].sum() * N_TEST / n
n_amb_test = amb.mean() * N_TEST
print(f"\n  Orcamento de erro: confiante+media ja consomem "
      f"{e_conf + e_med:.0f} linhas no teste")
print(f"  (confiante {e_conf:.1f} + media {e_med:.1f})")
print(f"\n  {'alvo':<8} {'erros ok':>9} {'sobra p/ ambigua':>18} "
      f"{'erro ambigua exigido':>22}")
for alvo in (0.86, 0.90, 0.94, 0.95, 0.96):
    budget = (1 - alvo) * N_TEST
    sobra = budget - (e_conf + e_med)
    exigido = sobra / n_amb_test * 100
    tag = "  <-- impossivel" if sobra < 0 else ""
    print(f"  {alvo:<8.2f} {budget:>9.0f} {sobra:>18.0f} "
          f"{exigido:>21.1f}%{tag}")
print(f"\n  hoje a massa ambigua erra {err[amb].mean()*100:.1f}%.")
print("  Para 0.94 ela teria de errar ~3.5% — ou seja, quase ZERO, com")
print("  probabilidades medias de 0.53. Nao existe modelo que faca isso")
print("  sem informacao nova. Para 0.86, o exigido e ~31%, factivel.")
