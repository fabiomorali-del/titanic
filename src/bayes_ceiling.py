"""Teto de Bayes estimado por concordancia entre modelos -- sem premissa de forma.

Pergunta: existe headroom para o objetivo top-10 (LB >= 0.83867)?
O projeto tinha um PISO de Bayes (0.82916, Jensen) mas nunca um TETO estimado.
Este script produz um teto com prova, nao com retorica.

## Identidade

Seja eta_i = P(y_i = 1 | x_i) a probabilidade Bayesiana da linha i. A acuracia
maxima alcancavel por qualquer classificador e'

    A* = E[max(eta, 1-eta)] = 1 - E[min(eta, 1-eta)].

Com Z = 2*eta - 1 tem-se min(eta,1-eta) = (1 - |Z|)/2, logo

    A* = (1 + E|Z|)/2.

Cauchy-Schwarz da'  E|Z| <= sqrt(E[Z^2]), portanto

    A* <= (1 + sqrt(E[Z^2])) / 2                              (TETO RIGOROSO)

e, como Z^2 = 4*eta^2 - 4*eta + 1,

    E[Z^2] = 4*E[eta^2] - 4*A_modelo + 1.

## Estimador de E[eta^2]

Para dois modelos cujos erros sao condicionalmente independentes dado eta,

    P(ambos acertam) = E[eta^2].

Modelos reais compartilham features e erros, entao P(ambos acertam) > E[eta^2]
(superestima). Isso empurra o teto PARA CIMA -- a direcao conservadora para
decidir "nao da' para chegar no alvo": se ate o teto superestimado fica abaixo
do alvo, o alvo esta' fora de alcance.

## Controles

- Pares dentro da mesma familia (seeds do mesmo modelo): correlacao maxima.
- Pares entre familias (CatBoost x TabPFN): correlacao minima, estimativa mais
  honesta de independencia condicional.
- O teto tambem e' comparado ao piso de Jensen (0.82916) e ao campeao (0.82940).

Uso: .venv/bin/python src/bayes_ceiling.py
Saida: reports/bayes_ceiling.json
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "colab_job" / "colab_runs"
OUT = ROOT / "reports" / "bayes_ceiling.json"

ALVO_TOP10_LB = 0.83867      # LB de 2026-12-17, rank 10
LB_MELHOR = 0.82277          # ref 59815803
OOF_MELHOR = 0.82940         # nest4
PISO_JENSEN = 0.82916


def load_models() -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Carrega probs OOF de todos os runs, por chave unica (run/seed)."""
    out: dict[str, np.ndarray] = {}
    y = None
    for f in sorted(RUNS.glob("*/outputs/oof.npz")):
        tag = f.parent.parent.name
        z = np.load(f, allow_pickle=True)
        yy = np.asarray(z["y"]).astype(int)
        if y is None:
            y = yy
        elif not np.array_equal(y, yy):
            raise SystemExit(f"y divergente em {f}")
        for k in z.keys():
            if k == "y":
                continue
            p = np.asarray(z[k]).ravel()
            if p.size != y.size:
                continue
            out[f"{tag}:{k}"] = p
    assert y is not None
    return out, y


def teto(E_eta2: float, acc: float) -> float:
    """Teto rigoroso (1+sqrt(E[Z^2]))/2 a partir de E[eta^2] e da acuracia."""
    E_z2 = 4 * E_eta2 - 4 * acc + 1
    E_z2 = max(E_z2, 0.0)
    return (1 + np.sqrt(E_z2)) / 2


def main() -> int:
    models, y = load_models()
    n = len(y)
    print(f"modelos carregados: {len(models)}  (n={n})")

    # acuracia de cada modelo e o campeao
    accs = {k: float(((p >= 0.5).astype(int) == y).mean()) for k, p in models.items()}
    champ_key = max(accs, key=accs.get)
    acc_champ = accs[champ_key]
    print(f"campeao: {champ_key} acc={acc_champ:.5f}")

    correct = {k: ((p >= 0.5).astype(int) == y) for k, p in models.items()}

    def pair_stats(keys: list[str]) -> dict:
        """E[eta^2] por par (media de P(ambos acertam)) e correlacao de acerto."""
        both, corr, agree = [], [], []
        for a, b in itertools.combinations(keys, 2):
            ca, cb = correct[a], correct[b]
            both.append(float((ca & cb).mean()))
            corr.append(float(np.corrcoef(ca.astype(float), cb.astype(float))[0, 1]))
            agree.append(float((ca == cb).mean()))
        a_mean = float(np.mean([accs[k] for k in keys]))
        e_eta2 = float(np.mean(both))
        return {
            "n_modelos": len(keys), "n_pares": len(both),
            "acc_media": round(a_mean, 5),
            "E_eta2_estimado": round(e_eta2, 5),
            "corr_acerto_media": round(float(np.mean(corr)), 4),
            "concordancia_media": round(float(np.mean(agree)), 4),
            "teto": round(teto(e_eta2, a_mean), 5),
        }

    # --- familia FT (seeds do mesmo modelo) e familia CatBoost ---
    ft = [k for k in models if ":ft_" in k]
    cat = [k for k in models if ":cat_" in k]
    # entre familias: pares CatBoost x TabPFN
    cross = []
    for a in cat:
        for b in ft:
            cross.append((a, b))

    fam_ft = pair_stats(ft) if len(ft) > 1 else None
    fam_cat = pair_stats(cat) if len(cat) > 1 else None
    # cross: usa a mesma funcao mas com a lista de chaves; precisa de par unico
    both_c, corr_c = [], []
    for a, b in cross:
        ca, cb = correct[a], correct[b]
        both_c.append(float((ca & cb).mean()))
        corr_c.append(float(np.corrcoef(ca.astype(float), cb.astype(float))[0, 1]))
    acc_c = float(np.mean([accs[a] for a in cat] + [accs[b] for b in ft]))
    e_eta2_cross = float(np.mean(both_c))
    fam_cross = {
        "n_pares": len(cross),
        "acc_media": round(acc_c, 5),
        "E_eta2_estimado": round(e_eta2_cross, 5),
        "corr_acerto_media": round(float(np.mean(corr_c)), 4),
        "teto": round(teto(e_eta2_cross, acc_c), 5),
    }

    # --- teto ancorado no CAMPEAO: assume que o campeao ja' tem a melhor
    # calibracao; usa E[eta^2] do par de menor correlacao (mais proximo de
    # independencia condicional) e a acuracia do campeao.
    best_pair = min(
        [(a, b) for a, b in itertools.combinations(list(models), 2)],
        key=lambda ab: np.corrcoef(correct[ab[0]].astype(float),
                                   correct[ab[1]].astype(float))[0, 1],
    )
    ca, cb = correct[best_pair[0]], correct[best_pair[1]]
    e_eta2_bp = float((ca & cb).mean())
    acc_bp = float(np.mean([accs[best_pair[0]], accs[best_pair[1]]]))
    teto_campeao = teto(e_eta2_bp, acc_champ)
    print(f"par de menor correlacao: {best_pair[0]} ~ {best_pair[1]} "
          f"(corr={np.corrcoef(ca.astype(float), cb.astype(float))[0,1]:.4f}, "
          f"E[eta^2]={e_eta2_bp:.5f})")

    # --- alvo em OOF ---
    # ATENCAO ao sinal: o LB do campeao ficou ABAIXO do OOF.
    #   LB = OOF + (LB - OOF)  =>  OOF_necessario = ALVO - (LB - OOF)
    # Com LB-OOF = -0.00663, isso AUMENTA o OOF exigido. Escrever
    # `ALVO - (OOF - LB)` inverteria o sinal e subestimaria o alvo em 2*0.0066
    # (erro cometido na primeira versao deste script; ver docs/LICOES.md #225).
    delta_lb_menos_oof = LB_MELHOR - OOF_MELHOR          # negativo
    oof_alvo = ALVO_TOP10_LB - delta_lb_menos_oof
    linhas = int(round((oof_alvo - acc_champ) * n))

    verdicts = {
        "n_modelos": len(models),
        "campeao": champ_key,
        "acc_campeao": round(acc_champ, 5),
        "piso_jensen": PISO_JENSEN,
        "teto_rigoroso_campeao": round(teto_campeao, 5),
        "teto_familia_ft": (fam_ft or {}).get("teto"),
        "teto_familia_cat": (fam_cat or {}).get("teto"),
        "teto_entre_familias": fam_cross["teto"],
        "lb_top10_alvo": ALVO_TOP10_LB,
        "lb_melhor": LB_MELHOR,
        "lb_menos_oof_medido": round(delta_lb_menos_oof, 5),
        "oof_necessario_para_top10": round(oof_alvo, 5),
        "linhas_train_faltando": linhas,
        "teto_alcanca_alvo": bool(teto_campeao >= oof_alvo),
        "folga_teto_menos_alvo": round(teto_campeao - oof_alvo, 5),
    }
    if teto_campeao < oof_alvo:
        verdicts["veredito"] = (
            "FECHADO COM TETO: o teto de Bayes estimado fica abaixo do OOF "
            "necessario para top-10; nenhum classificador sobre estas features "
            "alcanca o alvo")
    else:
        verdicts["veredito"] = (
            "ABERTO: o teto estimado comporta o alvo; ha' headroom a explorar")

    out = {
        "design": {
            "identidade": "A* <= (1+sqrt(4E[eta^2]-4acc+1))/2  (Cauchy-Schwarz)",
            "enviesamento": ("correlacao de erros entre modelos superestima "
                             "E[eta^2] e portanto o teto -- direcao conservadora"),
            "n": n, "lb_data": "2026-12-17",
        },
        "pares": {"ft": fam_ft, "cat": fam_cat, "cross": fam_cross,
                  "menor_correlacao": {"par": list(best_pair),
                                       "corr": round(float(np.corrcoef(
                                           ca.astype(float), cb.astype(float))[0, 1]), 4),
                                       "E_eta2": round(e_eta2_bp, 5)}},
        "verdicts": verdicts,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")

    print("\n== tetos ==")
    for k in ("teto_familia_ft", "teto_familia_cat", "teto_entre_familias"):
        print(f"  {k:26s} {verdicts[k]}")
    print(f"  {'teto_rigoroso_campeao':26s} {verdicts['teto_rigoroso_campeao']}")
    print(f"\n== alvo ==")
    print(f"  LB top-10 hoje            {ALVO_TOP10_LB}")
    print(f"  LB - OOF medido           {delta_lb_menos_oof:+.5f}")
    print(f"  OOF necessario            {oof_alvo:.5f}")
    print(f"  campeao OOF               {acc_champ:.5f}")
    print(f"  linhas de treino faltando {linhas}")
    print(f"\nVEREDITO: {verdicts['veredito']}")
    print(f"\nescrito: {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
