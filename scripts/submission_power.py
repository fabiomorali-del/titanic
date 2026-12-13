#!/usr/bin/env python3
"""Lei do Poder de Submissao -- implementacao executavel.

Dada a lista de edicoes de rotulo (quais linhas mudam), responde:
  - o piso de significancia e o poder de deteccao daquela edicao
  - se vale gastar uma submissao (Regra do Lote Minimo)
  - como agregar edicoes para maximizar ganho por submissao

A conta central: um candidato que flipa k linhas tem z-maximo sqrt(k/Deff),
independente da qualidade do modelo. Abaixo de k ~= 25*Deff nenhuma submissao
pode provar superioridade a 5 sigma, mesmo acertando todas as linhas.

Uso:
    from submission_power import PowerLaw
    law = PowerLaw(n_test=4277, deff=1.1574)
    law.verdict(k=99, e_oof=0.0024)      # vale enviar?
    law.min_k_for_effect(e=0.005)        # quantas linhas preciso mudar?
    law.aggregate([(g1, k1), (g2, k2)])  # somar edicoes
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# z_{1-alpha/2} + z_{1-beta} para alpha=0.05 bilateral e poder 80%.
Z_ALPHA_2 = 1.959963985
Z_BETA_80 = 0.841621234
Z_MIN_POWER = Z_ALPHA_2 + Z_BETA_80  # 2.801585219


@dataclass(frozen=True)
class Verdict:
    k: int
    e_oof: float
    e_min: float
    sd: float
    z_expected: float
    z_max: float
    should_submit: bool
    reason: str


class PowerLaw:
    """Piso de deteccao de uma submissao de leaderboard.

    n_test : numero de linhas do conjunto de avaliacao
    deff   : efeito de desenho (Kish). 1.0 = linhas independentes.
             Para dados agrupados, deff = 1 + (m_mean - 1) * ICC.
    """

    def __init__(self, n_test: int, deff: float = 1.0,
                 alpha: float = 0.05, power: float = 0.80) -> None:
        if n_test <= 0:
            raise ValueError("n_test deve ser positivo")
        if deff < 1.0:
            raise ValueError("deff >= 1 por construcao (Kish)")
        self.n_test = n_test
        self.deff = deff
        self.alpha = alpha
        self.power = power
        # z_min cai para o z unilateral quando se pede so significancia
        self.z_min = Z_MIN_POWER if power >= 0.80 else Z_ALPHA_2

    # ---------- nucleo ----------

    def sd(self, k: int) -> float:
        """Desvio-padrao do deslocamento de acc sob H0, para k flips."""
        return math.sqrt(k * self.deff) / self.n_test

    def e_min(self, k: int) -> float:
        """Menor eficiencia liquida por flip detectavel com o poder pedido."""
        return self.z_min * self.sd(k)

    def e_crit(self, k: int) -> float:
        """Menor eficiencia liquida por flip significativa a alpha (sem poder)."""
        return Z_ALPHA_2 * self.sd(k)

    def z_max(self, k: int) -> float:
        """z-score maximo atingivel acertando TODAS as k linhas."""
        return math.sqrt(k / self.deff)

    def min_k_for_effect(self, e: float) -> int:
        """Menor k que permite detectar eficiencia e com o poder pedido.

        Resolve e_min(k) = e:
            z * sqrt(k*deff)/N = e
            k = (e*N/z)^2 / deff
        """
        if e <= 0:
            raise ValueError("e deve ser positivo")
        k = (e * self.n_test / self.z_min) ** 2 / self.deff
        return math.ceil(k)

    def min_k_for_sigma(self, sigma: float) -> int:
        """Menor k que permite atingir z=sigma acertando todas as linhas."""
        return math.ceil((sigma ** 2) * self.deff)

    # ---------- uso ----------

    def verdict(self, k: int, e_oof: float, margin: float = 1.0,
                m_candidates: int = 1) -> Verdict:
        """Vale enviar?

        k            : linhas flipadas
        e_oof        : eficiencia liquida por flip medida no OOF (phi_hat)
        margin       : multiplicador do piso (use 2.0 para exigir margem dupla)
        m_candidates : quantos candidatos voce comparou olhando o OOF.
                       Se >1, phi e' deflacionado pela maldicao do vencedor.
        """
        if k < 0:
            raise ValueError("k nao pode ser negativo")
        if k == 0:
            return Verdict(0, 0.0, 0.0, 0.0, 0.0, 0.0, False,
                           "flipa zero linhas: nao muda nada por definicao")
        sd = self.sd(k)
        thr = self.e_min(k) * margin
        # maldicao do vencedor: escolher o melhor de m infla phi em sqrt(2 ln m) sd
        defl = 0.0
        if m_candidates > 1:
            defl = math.sqrt(2.0 * self.deff * math.log(m_candidates) / k)
        e_eff = e_oof - defl
        z_exp = e_eff * k / (sd * self.n_test)  # = e_eff*sqrt(k/deff)
        # teste UNILATERAL: so' ganho positivo justifica gastar um slot.
        # (usar abs() aqui marcaria efeito negativo como "detectavel")
        ok = e_eff >= thr
        if ok:
            why = (f"phi_eff={e_eff:+.5f} >= piso {thr:.5f}: detectavel "
                   f"(z_esperado={z_exp:+.2f})")
        elif e_eff <= -thr:
            why = (f"phi_eff={e_eff:+.5f} <= -piso {thr:.5f}: candidato "
                   f"provavelmente PIOR -- nao enviar")
        else:
            why = (f"phi_eff={e_eff:+.5f} < piso {thr:.5f}: INDETECTAVEL -- "
                   f"ganho esperado dentro do ruido de {k} flips")
        if m_candidates > 1:
            why = (f"phi_hat={e_oof:+.5f} - deflacao {defl:.5f} (m={m_candidates}) "
                   f"-> " + why)
        return Verdict(k, e_eff, thr, sd, z_exp, self.z_max(k), ok, why)

    def deflation(self, k: int, m_candidates: int) -> float:
        """Desconto na eficiencia por escolher o melhor de m candidatos."""
        if m_candidates <= 1:
            return 0.0
        return math.sqrt(2.0 * self.deff * math.log(m_candidates) / k)

    def aggregate(self, edits: list[tuple[float, int]]) -> dict:
        """Soma edicoes (ganho_liquido, n_flips) e devolve o SNR do portfolio.

        Util para a Regra do Lote Minimo: em vez de N submissoes com k pequeno,
        uma submissao com sum(k) flips tem z esperado sqrt(sum k * phi^2 / Deff),
        que cresce como sqrt do total.
        """
        if not edits:
            raise ValueError("lista de edicoes vazia")
        G = sum(g for g, _ in edits)
        K = sum(k for _, k in edits)
        if K <= 0:
            raise ValueError("total de flips deve ser positivo")
        phi = G / K
        return {
            "n_flips_total": K,
            "ganho_liquido_total": G,
            "eficiencia": phi,
            "sd": self.sd(K),
            "delta_acc_esperado": G / self.n_test,
            "z_esperado": phi * math.sqrt(K / self.deff),
            "e_min": self.e_min(K),
            "vale_agregar": abs(phi) >= self.e_min(K),
        }

    def accept_edit(self, g_new: float, k_new: int,
                    G_cur: float, K_cur: int) -> bool:
        """Teorema da agregacao: a edicao melhora o SNR do portfolio?

        Forma exata (5): (G+g)^2/(K+k) > G^2/K
        No limite K >> k vira phi > mu/2 (criterio da meia-eficiencia).
        """
        if K_cur < 0 or k_new < 0:
            raise ValueError("contagens nao podem ser negativas")
        if K_cur == 0:
            return g_new > 0
        return (G_cur + g_new) ** 2 / (K_cur + k_new) > G_cur ** 2 / K_cur

    # ---------- relatorio ----------

    def table(self, ks: tuple[int, ...] = (50, 100, 250, 500, 1000, 2000)) -> str:
        head = (f"{'k':>6} {'e_min80':>10} {'e_crit05':>10} {'z_max':>8}")
        lines = [head, "-" * len(head)]
        for k in ks:
            lines.append(f"{k:>6} {self.e_min(k):>10.5f} "
                         f"{self.e_crit(k):>10.5f} {self.z_max(k):>8.2f}")
        return "\n".join(lines)


def deff_from_groups(groups, errors) -> float:
    """Efeito de desenho (Kish) a partir de grupos e erros binarios 0/1.

    Deff = 1 + (m_mean - 1) * ICC, com ICC da ANOVA one-way.
    """
    import numpy as np

    groups = np.asarray(groups)
    errors = np.asarray(errors, dtype=float)
    if len(groups) != len(errors):
        raise ValueError("grupos e erros com tamanhos diferentes")

    df = {}
    for g, e in zip(groups, errors):
        df.setdefault(g, []).append(e)
    sizes = np.array([len(v) for v in df.values()], dtype=float)
    means = np.array([np.mean(v) for v in df.values()], dtype=float)

    k = len(sizes)
    N = sizes.sum()
    grand = errors.mean()

    msb = (sizes * (means - grand) ** 2).sum() / (k - 1)
    # .sum() escalar por grupo: usar sum() do builtin aqui somaria ARRAYS de
    # tamanhos diferentes e propagaria um array para msb/msw -> crash em <=0.
    within_ss = sum(
        float(((np.asarray(v, dtype=float) - np.mean(v)) ** 2).sum())
        for v in df.values()
    )
    within_df = sum(len(v) - 1 for v in df.values())
    msw = within_ss / within_df if within_df > 0 else 0.0
    n0 = (N - (sizes ** 2).sum() / N) / (k - 1)

    if msb + (n0 - 1) * msw <= 0:
        return 1.0
    icc = (msb - msw) / (msb + (n0 - 1) * msw)
    deff = 1 + (sizes.mean() - 1) * max(icc, 0.0)
    return max(deff, 1.0)


if __name__ == "__main__":
    law = PowerLaw(n_test=4277, deff=1.1574)
    print("Lei do Poder de Submissao  (N=4277, Deff=1.1574)")
    print(law.table())
    print()
    print("k minimo para 5 sigma, mesmo acertando tudo:",
          law.min_k_for_sigma(5.0))
    print("k minimo para detectar phi=0.005 @80% poder:",
          law.min_k_for_effect(0.005))
    print("k minimo para detectar phi=0.010 @80% poder:",
          law.min_k_for_effect(0.010))
    print()
    print("-- verdict SEM correcao de selecao (m=1) --")
    for k, e in [(99, 0.0024), (153, 0.1373), (2000, 0.10)]:
        v = law.verdict(k, e)
        print(f"[k={k:>4} phi={e:+.4f}] enviar={v.should_submit} :: {v.reason}")
    print()
    print("-- verdict COM correcao de selecao (m=6 limiares varridos) --")
    print("   (foi assim que thr=0.515 parecia bom e falhou no LB)")
    for k, e in [(153, 0.1373), (208, 0.0481), (99, 0.0024)]:
        v = law.verdict(k, e, m_candidates=6)
        print(f"[k={k:>4} phi={e:+.4f} m=6] enviar={v.should_submit} :: {v.reason}")
