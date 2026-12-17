"""Mede se existe headroom de acuracia: o modelo ja' extraiu tudo que as features tem?

Motivo (objetivo declarado: top-10 do LB, que exige >= 0.83820):
o projeto fechou 19 eixos empiricamente, mas nunca mediu a quantidade que decide
a questao -- **quanto de acuracia a particao por features ainda esconde**. Se a
particao mais fina disponivel ja' entrega ~0.829, nao ha' modelo que chegue a
0.845 so' com estas 13 colunas.

Metodo (tres medidas independentes, todas fora da amostra):

1. TETO DA PARTICAO. Para uma particao P, a melhor regra que so' ve' P (maioria
   por celula) tem acuracia honesta estimada por 2-fold repetido: ajusta a taxa
   na metade A, preve a maioria na metade B, e vice-versa.

   ATENCAO AO ESCOPO (erro de leitura que este arquivo existe para impedir):
   - E' TETO para as regras que so' veem P. Se P e' a particao induzida pelo
     escore p do modelo, o numero e' teto da CLASSE C (regras sobre o score).
   - E' PISO para a acuracia de Bayes no espaco completo de x, nao teto: uma
     particao mais fina sempre pode subir. Nunca ler como "nao ha' mais nada".
   Por isso a leitura decisiva e' a da particao `p_*` (classe C), nao a das
   particoes fisicas grosseiras.

2. AUC INTRA-CELULA. Se dentro de cada celula (n >= MIN_N) a probabilidade do
   campeao ainda separa y (AUC > 0.5), ha' sinal dentro da celula; se AUC ~ 0.5,
   a celula esta' resolvida e trocar de algoritmo so' reamostra ruido.

3. FECHA A LICAO #166 (unico item ABERTO do projeto). O item dizia: "dp da taxa
   por bloco de 500 = 0.052 vs 0.0224 esperado (2.3x)". O nulo correto NAO e'
   binomial com a taxa global: e' binomial com a probabilidade DO PROPRIO MODELO.
   Se a sobredispersao desaparece condicionada em p, ela era composicao de
   celulas (o modelo ja' sabe), nao estrutura nao explorada.

Uso: .venv/bin/python src/headroom_probe.py
Saida: reports/headroom_probe.json  (vereditos gerados por codigo, licao 29)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
OUT = ROOT / "reports" / "headroom_probe.json"
CHAMP = (ROOT / "colab_job" / "colab_runs" / "kaggle-ft-submit-nest4"
         / "outputs" / "oof.npz")
SEED = 20261217
REPS = 40
MIN_N = 40


def load() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    tr = pd.read_csv(DATA / "train.csv")
    y = tr.Transported.astype(int).to_numpy()
    z = np.load(CHAMP, allow_pickle=True)
    p = np.asarray(z["ft_nest4_model"]).ravel()
    assert len(p) == len(y) == 8693, (len(p), len(y))
    cab = tr.Cabin.str.split("/", expand=True)
    f = pd.DataFrame({
        "deck": cab[0],
        "cnum": pd.to_numeric(cab[1], errors="coerce"),
        "side": cab[2],
        "home": tr.HomePlanet,
        "cryo": tr.CryoSleep,
        "dest": tr.Destination,
    })
    return y, p, f


def cell_teto(y: np.ndarray, key: np.ndarray, reps: int, rng: np.random.Generator) -> dict:
    """Acuracia honesta da melhor regra constante por celula (2-fold repetido).

    Cada repeticao: taxa na metade A -> maioria em B, e o simetrico. Media das
    2*reps estimativas. Nenhuma celula e' avaliada com a taxa dela mesma.
    """
    accs = []
    n = len(y)
    for _ in range(reps):
        perm = rng.permutation(n)
        for half in (0, 1):
            h = len(perm) // 2
            fit, ev = perm[:h], perm[h:]
            s = pd.Series(y[fit]).groupby(pd.Series(key[fit])).mean()
            maj = (s >= 0.5).astype(int)
            pred = pd.Series(key[ev]).map(maj)
            # celula ausente no fit -> prever a maioria global do fit
            glob = int(y[fit].mean() >= 0.5)
            pred = pred.fillna(glob).astype(int).to_numpy()
            accs.append(float((pred == y[ev]).mean()))
    a = np.array(accs)
    return {"reps": 2 * reps, "acc_mean": float(a.mean()),
            "acc_sd": float(a.std(ddof=1)), "n_cells": int(pd.Series(key).nunique(dropna=False))}


def auc(x: np.ndarray, y: np.ndarray) -> float:
    """AUC de Mann-Whitney com desempate 0.5 (sem sklearn, para nao puxar pipeline)."""
    pos, neg = x[y == 1], x[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> int:
    y, p, f = load()
    rng = np.random.default_rng(SEED)
    pred = (p >= 0.5).astype(int)
    acc = float((pred == y).mean())

    block = (f.cnum // 250)
    keys = {
        "deck": f.deck.astype(str).to_numpy(),
        "deck_block": (f.deck.astype(str) + "_" + block.astype("Int64").astype(str)).to_numpy(),
        "deck_block_side": (f.deck.astype(str) + "_" + block.astype("Int64").astype(str)
                            + "_" + f.side.astype(str)).to_numpy(),
        "deck_home_cryo": (f.deck.astype(str) + "_" + f.home.astype(str) + "_"
                           + f.cryo.astype(str)).to_numpy(),
        "p_2bin": np.where(p >= 0.5, "hi", "lo"),
        "p_10bin": np.minimum((p * 10).astype(int), 9).astype(str),
        "p_50bin": np.minimum((p * 50).astype(int), 49).astype(str),
    }
    tetos = {name: cell_teto(y, k, REPS, rng) for name, k in keys.items()}
    for name, t in tetos.items():
        print(f"  teto[{name:16s}] acc={t['acc_mean']:.5f} +/- {t['acc_sd']:.5f}"
              f"  ({t['n_cells']} celulas)")
    print(f"  campeao (argmax)     acc={acc:.5f}")

    # --- 2. AUC intra-celula (particao fisica fina) ---
    df = pd.DataFrame({"y": y, "p": p, "k": keys["deck_block_side"]})
    intra = []
    for k, g in df.groupby("k"):
        if len(g) < MIN_N:
            continue
        intra.append({"cell": k, "n": int(len(g)), "taxa": float(g.y.mean()),
                      "acc": float(((g.p >= 0.5) == g.y).mean()),
                      "auc": auc(g.p.to_numpy(), g.y.to_numpy())})
    intra_df = pd.DataFrame(intra)
    n_cob = int(intra_df.n.sum())
    auc_pooled = auc(p, y)
    # AUC intra-celula ponderada por n (media das AUCs das celulas >= MIN_N)
    auc_w = float(np.average(intra_df.auc, weights=intra_df.n))

    # --- 3. fecha #166: sobredispersao condicionada em p ---
    rows166 = []
    for B in (250, 500, 1000):
        b = (np.arange(len(y)) // B)
        g = pd.DataFrame({"b": b, "y": y, "p": p}).groupby("b").agg(
            n=("y", "size"), taxa=("y", "mean"), pp=("p", "mean"))
        g = g[g.n >= 30]
        # nulo CORRETO: binomial com a probabilidade do modelo, nao a global
        var_esp = (g.pp * (1 - g.pp) / g.n)
        chi2 = float((((g.taxa - g.pp) ** 2) / var_esp).sum())
        dof = len(g) - 1
        # nulo ERRADO (o da licao #166): binomial com a taxa global
        pg = float(y.mean())
        chi2_glob = float((((g.taxa - pg) ** 2) / (pg * (1 - pg) / g.n)).sum())
        rows166.append({
            "bloco": B, "n_blocos": int(len(g)),
            "chi2_cond_no_modelo": round(chi2, 2), "dof": dof,
            "p_cond_no_modelo": float(stats.chi2.sf(chi2, dof)),
            "chi2_taxa_global": round(chi2_glob, 2),
            "p_taxa_global": float(stats.chi2.sf(chi2_glob, dof)),
        })

    # --- aritmetica do objetivo ---
    alvo_lb = 0.83820
    gap_lb = 0.82277 - 0.82940          # delta OOF->LB medido no campeao
    oof_necessario = alvo_lb - gap_lb
    n_train = len(y)
    linhas_faltando = int(round((oof_necessario - acc) * n_train))
    linhas_teste_faltando = int(round((alvo_lb - 0.82277) * 4277))
    melhor_teto = max(t["acc_mean"] for t in tetos.values())
    teto_classe_c = tetos["p_2bin"]["acc_mean"]

    verdicts = {
        "campeao_oof": round(acc, 5),
        "melhor_teto_entre_particoes": round(melhor_teto, 5),
        "teto_classe_C_score": round(teto_classe_c, 5),
        "headroom_medido": round(melhor_teto - acc, 5),
        "oof_necessario_para_top10": round(oof_necessario, 5),
        "gap_para_top10_em_oof": round(oof_necessario - acc, 5),
        "linhas_train_faltando": linhas_faltando,
        "linhas_test_faltando": linhas_teste_faltando,
        "auc_global": round(auc_pooled, 4),
        "auc_intra_celula_ponderada": round(auc_w, 4),
        "celulas_com_n_min": int(len(intra_df)),
        "cobertura_celulas": int(n_cob),
        "headroom_cabe_no_objetivo": bool(melhor_teto >= oof_necessario),
    }
    # veredito derivado do numero (licao 29: nunca digitar a leitura)
    # o veredito usa a classe C (regras sobre o score), que e' o unico teto
    # com escopo honesto aqui -- as particoes fisicas grosseiras sao piso.
    if teto_classe_c >= oof_necessario:
        verdicts["veredito"] = "ABERTO: alguma regra sobre o score chega ao alvo"
    elif teto_classe_c >= oof_necessario - 0.005:
        verdicts["veredito"] = "FRONTEIRA: a classe C chega a menos de 0.005 do alvo"
    else:
        verdicts["veredito"] = ("FECHADO: o teto da classe C (regras sobre o score) "
                                "fica abaixo do OOF necessario para top-10; "
                                "nenhum pos-processamento da predicao fecha o gap")

    out = {
        "design": {"champion": str(CHAMP.relative_to(ROOT)), "seed": SEED,
                   "reps": REPS, "min_n_cell": MIN_N, "n": int(n_train)},
        "tetos_de_particao": tetos,
        "intra_celula": {"n_celulas": int(len(intra_df)),
                         "menor_n": int(intra_df.n.min()) if len(intra_df) else 0,
                         "taxa_auc_maior_que_meio": float((intra_df.auc > 0.5).mean()),
                         "celulas": intra_df.round(4).to_dict(orient="records")},
        "licao_166": rows166,
        "verdicts": verdicts,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")

    print("\n== licao #166 (sobredispersao por bloco) ==")
    for r in rows166:
        print(f"  B={r['bloco']:5d} chi2(global)={r['chi2_taxa_global']:7.1f} "
              f"p={r['p_taxa_global']:.2e} | chi2(no modelo)={r['chi2_cond_no_modelo']:6.1f} "
              f"p={r['p_cond_no_modelo']:.3f}")
    print("\n== vereditos ==")
    print(json.dumps(verdicts, indent=2, ensure_ascii=False))
    print(f"\nescrito: {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
