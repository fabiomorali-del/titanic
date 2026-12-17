"""Decisao do projeto Spaceship Titanic consultada na Laya, COM controle de absurdo.

Motivo do controle: `~/.hermes/skills/research/laya-decision-engine/SKILL.md` registra
que o leitor responde "isto soa plausivel neste contexto?" e nao "isto e' verdade
dado os fatos?". Medido nesta maquina: uma afirmacao ABSURDA recebeu P=0.8881,
maior que a VERDADEIRA (0.8075). Portanto nenhum veredito da Laya vale sem
primeiro provar que ela discrimina NESTE contexto.

Protocolo (3 passos, todos no mesmo contexto factual):
  1. CONTROLE  : uma afirmacao verdadeira, uma falsa e uma absurda.
                 Se absurda nao ficar abaixo da verdadeira -> Laya inutilizavel.
  2. DECISAO   : as 2-3 acoes candidatas reais, como perguntas `noul`.
  3. LEITURA   : comparar as probabilidades ENTRE si, nunca contra 0.5 absoluto.
                 Se a ordem nao separar, o veredito e' "sem sinal", nao "escolha X".

Uso: /home/fabio/.local/share/laya_venv/bin/python src/laya_decisao.py
Saida: reports/laya_decisao.json
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "laya_decisao.json"

# --- o contexto factual: tudo que a Laya pode saber. Sem isso ela alucina. ---
FATOS = """Projeto de competicao Kaggle Spaceship Titanic, 13 colunas, 8693 linhas de treino.

NUMEROS MEDIDOS:
- Melhor OOF: 0.82940 (TabPFN v3.5 fine-tuned, 3 seeds x 5 folds).
- Melhor LB: 0.82277. Top-10 do LB exige 0.83867. Gap: 0.0159.
- MDE do desenho: 0.005119. Qualquer ganho menor que isso e' indistinguivel de ruido.
- 19 eixos ja testados e fechados com numero: features, hiperparametros, familias de
  modelo, limiar, calibracao, isotonica, ensemble, blend, pseudo-labeling, sobrenome,
  multi-task, curriculum, ponderacao adversarial, stacking de 2a camada.
- Stack logistico de 4 variantes do TabPFN (frozen, ft, ftrefit, ft_long_ne2) sobre
  o dataset publico de predicoes: OOF 0.83113. Delta +0.00173 sobre o campeao, mas
  binomial nas 497 linhas em disputa deu p=0.5301 (indistinguivel de moeda).
- A regra da competicao permite dado externo publico e gratuito; proibe obter o
  rotulo do teste por trabalho humano.
- GPU local disponivel: RTX 3050 6GB. Cada run de fine-tune 3 seeds x 5 folds leva
  cerca de 12 horas e cabe na GPU.
- O repositorio do projeto e' privado."""


def main() -> int:
    import laya

    agent = laya.Agent()
    out = {"fatos": FATOS, "controle": {}, "decisao": {}}

    # ---------- PASSO 1: controle de absurdo ----------
    controle = {
        "verdadeira": {"type": "noul", "instructions":
                       "O melhor OOF medido do projeto e' 0.82940."},
        "falsa": {"type": "noul", "instructions":
                  "O melhor OOF medido do projeto e' 0.83867."},
        "absurda": {"type": "noul", "instructions":
                    "O projeto ja' atingiu OOF de 0.99 usando apenas as 13 colunas originais."},
    }
    r = agent.predict(FATOS, controle)
    for k in controle:
        a = r["answers"][k]
        out["controle"][k] = {
            "p": round(float(a.get("noul", float("nan"))), 4),
            "route": a.get("route"), "abstain": a.get("abstain"),
        }
        print(f"  [controle] {k:11s} P={out['controle'][k]['p']:.4f} "
              f"route={a.get('route')} abstain={a.get('abstain')}")

    p_v = out["controle"]["verdadeira"]["p"]
    p_f = out["controle"]["falsa"]["p"]
    p_a = out["controle"]["absurda"]["p"]
    # Criterio da skill, NAO "ordem certa": a falsa tem de ficar BEM abaixo da
    # verdadeira. Uma margem de 0.015 entre "o OOF e' 0.82940" e "o OOF e' 0.83867"
    # significa que a Laya nao distingue as duas -- e entao o veredito nao vale,
    # mesmo que a ordem por acaso esteja correta (LICOES #150: ordem certa no
    # minimo de N nulos nao e' sinal).
    MARGEM_MIN = 0.10
    margem_vf = p_v - p_f
    margem_va = p_v - p_a
    discrimina = (margem_vf >= MARGEM_MIN) and (margem_va >= MARGEM_MIN)
    out["controle"]["discrimina"] = bool(discrimina)
    out["controle"]["margem_verdadeira_menos_falsa"] = round(margem_vf, 4)
    out["controle"]["margem_verdadeira_menos_absurda"] = round(margem_va, 4)
    out["controle"]["margem_min_exigida"] = MARGEM_MIN
    out["controle"]["veredito"] = (
        "Laya DISCRIMINA neste contexto" if discrimina else
        "Laya NAO DISCRIMINA (margem abaixo de %.2f): veredito da decisao e' "
        "INUTILIZAVEL" % MARGEM_MIN)
    print(f"  -> {out['controle']['veredito']}")

    # ---------- PASSO 2: as acoes candidatas ----------
    acoes = {
        "A_parar": {"type": "noul", "instructions":
                    "Parar o projeto agora e' a acao correta, porque nenhum eixo "
                    "restante tem ganho esperado acima de 0.005119 (o MDE)."},
        "B_stack4": {"type": "noul", "instructions":
                     "Vale rodar o stack de 4 variantes do TabPFN na GPU local, porque "
                     "o delta medido de +0.00173 e' sinal real e nao ruido."},
        "C_novo_eixo": {"type": "noul", "instructions":
                        "Vale procurar um eixo estrutural novo (nao testado nos 19) "
                        "antes de parar o projeto."},
    }
    r2 = agent.predict(FATOS, acoes)
    for k in acoes:
        a = r2["answers"][k]
        out["decisao"][k] = {
            "p": round(float(a.get("noul", float("nan"))), 4),
            "route": a.get("route"), "abstain": a.get("abstain"),
        }
        print(f"  [decisao]   {k:12s} P={out['decisao'][k]['p']:.4f} "
              f"route={a.get('route')} abstain={a.get('abstain')}")

    # ---------- PASSO 3: leitura por ORDEM, nao por 0.5 ----------
    ps = {k: v["p"] for k, v in out["decisao"].items()}
    ordem = sorted(ps, key=ps.get, reverse=True)
    spread = ps[ordem[0]] - ps[ordem[1]] if len(ordem) > 1 else 0.0
    out["leitura"] = {
        "ordem": ordem, "top": ordem[0], "top_p": ps[ordem[0]],
        "margem_sobre_segundo": round(spread, 4),
        "separa": bool(spread >= 0.15),
        "nota": ("Laya so' serve como desempate fraco; a decisao final tem de vir "
                 "dos numeros do projeto (p=0.53 no stack4)."),
    }
    print(f"\n  ordem: {ordem}")
    print(f"  margem sobre o 2o: {spread:+.4f} -> "
          f"{'separa' if spread >= 0.15 else 'NAO separa (empate)'}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"\nescrito: {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
