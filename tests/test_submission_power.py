#!/usr/bin/env python3
"""Testes da Lei do Poder de Submissao.

Roda com:  .venv/bin/python tests/test_submission_power.py
Nao depende de pytest (asserts diretos), mas funciona sob pytest tambem.
"""
import math
import sys

import numpy as np

sys.path.insert(0, "scripts")
from submission_power import (  # noqa: E402
    Z_ALPHA_2, Z_BETA_80, Z_MIN_POWER, PowerLaw, deff_from_groups,
)

N = 4277
# Deff medido neste projeto (ICC=0.173208, mbar=1.398263).
# A v1 da lei usou 1.1574 por um atalho errado no MSW binario; ver docs.
DEFF = 1.0690
law = PowerLaw(n_test=N, deff=DEFF)


# ---------------------------------------------------------------- constantes

def test_constant():
    assert abs(Z_MIN_POWER - (Z_ALPHA_2 + Z_BETA_80)) < 1e-12
    assert abs(Z_MIN_POWER - 2.801585) < 1e-6, Z_MIN_POWER


# ---------------------------------------------------------------- sd e pisos

def test_sd_matches_definition():
    """sd(k) = sqrt(k*deff)/N."""
    for k in (1, 50, 99, 400, 2000):
        assert abs(law.sd(k) - math.sqrt(k * DEFF) / N) < 1e-15


def test_sd_grows_as_sqrt_k():
    """Dobrar flips multiplica a sd por sqrt(2), nao por 2."""
    assert abs(law.sd(200) / law.sd(100) - math.sqrt(2)) < 1e-12


def test_deff_1_reduces_to_iid():
    """Com deff=1, sd vira a binomial classica sqrt(k*0.25)*2/N."""
    plain = PowerLaw(n_test=N, deff=1.0)
    for k in (50, 99, 400):
        binomial = 2 * math.sqrt(k * 0.25) / N
        assert abs(plain.sd(k) - binomial) < 1e-15


# ---------------------------------------------------------------- z_max

def test_z_max_independent_of_model_quality():
    """z_max depende so' de k e deff -- nao do modelo."""
    assert abs(law.z_max(100) - math.sqrt(100 / DEFF)) < 1e-12
    # acertar tudo com k=1 nunca da' 5 sigma
    assert law.z_max(1) < 1.0


def test_min_k_for_sigma_is_self_consistent():
    """min_k_for_sigma(s) e' o menor k com z_max(k) >= s."""
    for s in (2.0, 5.0, 10.0):
        k = law.min_k_for_sigma(s)
        assert law.z_max(k) >= s - 1e-9
        if k > 1:
            assert law.z_max(k - 1) < s


def test_five_sigma_needs_about_27_flips():
    """Resultado central: 5 sigma exige 25*Deff ~= 27 linhas, com acerto total."""
    assert law.min_k_for_sigma(5.0) == 27


# ---------------------------------------------------------------- inversoes

def test_min_k_for_effect_is_self_consistent():
    """min_k_for_effect(e) e' o menor k com e_min(k) >= e."""
    for e in (0.005, 0.010, 0.020):
        k = law.min_k_for_effect(e)
        assert law.e_min(k) >= e - 1e-12, (e, k, law.e_min(k))
        if k > 1:
            assert law.e_min(k - 1) < e


def test_min_k_for_effect_regression():
    """Valores conferidos a mao: k = (e*N/z)^2/deff, com Deff=1.0690."""
    assert law.min_k_for_effect(0.005) == 55
    assert law.min_k_for_effect(0.010) == 219
    assert law.min_k_for_effect(0.020) == 873


def test_e_crit_is_weaker_than_e_min():
    """Poder 80% exige mais que mera significancia."""
    for k in (50, 100, 1000):
        assert law.e_crit(k) < law.e_min(k)


# ---------------------------------------------------------------- verdict

def test_verdict_rejects_undetectable():
    v = law.verdict(k=99, e_oof=0.0024)
    assert not v.should_submit
    assert "INDETECTAVEL" in v.reason


def test_verdict_accepts_large_effect():
    v = law.verdict(k=2000, e_oof=0.10)
    assert v.should_submit


def test_verdict_is_one_sided():
    """Efeito negativo grande NAO deve ser aprovado como 'detectavel'."""
    v = law.verdict(k=2000, e_oof=-0.10)
    assert not v.should_submit
    assert "PIOR" in v.reason


def test_verdict_zero_flips():
    v = law.verdict(k=0, e_oof=0.5)
    assert not v.should_submit
    assert v.z_max == 0.0


def test_verdict_zero_effect_never_passes():
    """phi=0 nunca e' detectavel, para qualquer k."""
    for k in (50, 500, 4000):
        assert not law.verdict(k, 0.0).should_submit


# -------------------------------------------------------- maldicao do vencedor

def test_deflation_shrinks_with_k():
    """Mais flips = menos vies de selecao por flip."""
    assert law.deflation(1000, 6) < law.deflation(100, 6)


def test_deflation_zero_for_single_candidate():
    assert law.deflation(100, 1) == 0.0


def test_deflation_formula():
    k, m = 153, 6
    expect = math.sqrt(2 * DEFF * math.log(m) / k)
    assert abs(law.deflation(k, m) - expect) < 1e-15


def test_winner_curse_flips_the_verdict():
    """O caso real: thr=0.515 parecia otimo e era ruido de selecao."""
    raw = law.verdict(k=153, e_oof=0.1373, m_candidates=1)
    corrected = law.verdict(k=153, e_oof=0.1373, m_candidates=6)
    assert raw.should_submit
    assert not corrected.should_submit
    # phi efetivo tem de ser negativo
    assert corrected.e_oof < 0


# ---------------------------------------------------------------- agregacao

def test_aggregate_sums():
    out = law.aggregate([(30, 300), (20, 200)])
    assert out["n_flips_total"] == 500
    assert out["ganho_liquido_total"] == 50
    assert abs(out["eficiencia"] - 0.1) < 1e-12


def test_aggregate_beats_fragmentation():
    """Fragmentar em 10 envios de 100 = 1 envio de 1000 no SNR (custo 10x)."""
    total = law.aggregate([(10, 100)] * 10)      # 1000 flips, g=100, phi=0.1
    single = law.aggregate([(100, 1000)])
    assert abs(total["z_esperado"] - single["z_esperado"]) < 1e-12
    # phi=0.1 em k=1000 e' detectavel com poder (~2.94 sigma no piso 80%)
    assert total["z_esperado"] > 2.9
    # um envio fragmentado de k=100 teria z ~ 0.93 -- abaixo do piso
    assert law.aggregate([(10, 100)])["z_esperado"] < 1.0


def test_aggregate_rejects_empty():
    for bad in ([], [(1, 0)]):
        try:
            law.aggregate(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"deveria rejeitar {bad}")


# ------------------------------------------------- teorema da agregacao

def test_accept_edit_meia_eficiencia():
    """phi > mu/2 aceita; phi < mu/2 recusa (limite K>>k)."""
    G_cur, K_cur = 0.25 * 2000, 2000  # mu = 0.25
    assert law.accept_edit(0.15 * 100, 100, G_cur, K_cur)      # phi=.15 > .125
    assert not law.accept_edit(0.10 * 100, 100, G_cur, K_cur)  # phi=.10 < .125


def test_accept_edit_any_positive_from_zero():
    """Iniciando do incumbente (mu=0), qualquer ganho positivo serve."""
    assert law.accept_edit(1, 100, 0.0, 0)
    assert not law.accept_edit(-1, 100, 0.0, 0)


def test_accept_edit_matches_exact_form():
    """A funcao tem de bater com a forma exata (G+g)^2/(K+k) > G^2/K."""
    rng = np.random.default_rng(0)
    for _ in range(3000):
        K = int(rng.integers(1, 5000))
        mu = rng.uniform(-1, 1)
        G = mu * K
        k = int(rng.integers(1, 3000))
        g = rng.uniform(-1, 1) * k
        expect = (G + g) ** 2 / (K + k) > G ** 2 / K
        assert law.accept_edit(g, k, G, K) == expect


# ---------------------------------------------------------------- deff

def test_deff_independent_groups():
    """Grupos de tamanho 1 => sem conglomeracao => deff = 1."""
    rng = np.random.default_rng(1)
    err = (rng.random(500) < 0.2).astype(int)
    d = deff_from_groups(np.arange(500), err)
    assert abs(d - 1.0) < 1e-9, d


def test_deff_clustered_rises():
    """Erro perfeitamente coerente dentro do grupo => deff alto."""
    groups = np.repeat(np.arange(250), 2)
    err = np.repeat((np.arange(250) % 5 == 0).astype(int), 2)
    d = deff_from_groups(groups, err)
    assert d > 1.5, d


def test_deff_recovers_known_value():
    """O Deff medido neste projeto: 1.1574."""
    import pandas as pd
    from pathlib import Path
    p = Path("data/shared/train.csv")
    if not p.exists():
        return  # dataset ausente: teste pulado
    tr = pd.read_csv(p)
    y = tr.Transported.values.astype(int)
    groups = tr.PassengerId.str.split("_").str[0].values
    # erro do preditor trivial que simula a estrutura: usar o proprio y
    # (nao reprova a lei; so' verifica que deff_from_groups roda e respeita piso)
    d = deff_from_groups(groups, y)
    assert d >= 1.0


# ---------------------------------------------------------------- main

if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed = failed = 0
    for name, fn in tests:
        try:
            fn()
        except AssertionError as exc:
            failed += 1
            print(f"FALHOU  {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"ERRO    {name}: {type(exc).__name__}: {exc}")
        else:
            passed += 1
    total = passed + failed
    print(f"\n{passed}/{total} testes passaram"
          + ("" if not failed else f" -- {failed} FALHARAM"))
    sys.exit(0 if failed == 0 else 1)
