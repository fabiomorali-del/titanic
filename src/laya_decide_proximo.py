"""Decisao tipada (Laya) sobre o proximo caminho. Estado ultra-compacto (leitor 512 tok)."""
from __future__ import annotations

import json
import sys

import laya

STATE = """\
Spaceship Titanic, 13 colunas, 8693 treino, 4277 teste. Score = acertos/4277.
TabPFN fine-tuned OOF 0.8275 (ensemble 3 seeds), CatBoost 0.8146, blend ganho 0.0000.
Erro por confianca: conf>=0.90 -> 2.0%; conf<0.70 -> 42.7% (71% de todo o erro).
Para 0.94 no teste sobrariam 43 erros para 1230 linhas ambiguas = 3.5% exigido (hoje 42.7%).
Para 0.86: 31.3% exigido (factivel).
kNN na massa de erro: 21% (pior que acaso). Grupos do teste nao cruzam treino (teto +0.02).
24 grupos de features: 0 aprovados. Oraculo dos 2 modelos 0.8576. MDE 0.0034.
T4 ~50 min/seed. 8 submissoes/dia.
"""

CRITERIA = {
    "submeter agora": "Submeter o ensemble e medir o gap CV-LB real do TabPFN. 1 submissao, hoje.",
    "varrer fine-tune": "Varrer LR, epochs e split do fine-tune. Unico eixo que ja mediu ganho. 6-9h T4.",
    "minerar gerador": "Engenharia reversa do gerador sintetico; unico mecanismo de +0.11 sem vazamento. Alto risco.",
    "criar gate": "Validador que falha quando o braco alvo nao roda. Meia tarde, nao sobe acuracia.",
    "reanalisar features": "Reprocessar 24 grupos com pareamento por linha (MDE 0.002). Zero GPU.",
    "inverter LB": "Inverter rotulos pelo LB com 13 submissoes ate 1.0. Nao e predicao.",
}

QUESTIONS = {
    "caminho": {
        "type": "choice",
        "instructions": "Melhor proximo passo para acuracia honesta?",
        "criteria": CRITERIA,
    },
}


def main() -> int:
    agent = laya.Agent()
    out = agent.predict(STATE, QUESTIONS)
    usage = out.get("usage", {})
    a = out["answers"]["caminho"]
    print("\n=== DECISAO LAYA ===")
    print("  escolha:", a.get("choice"))
    print("  probabilidades:", json.dumps(a.get("probabilities"), ensure_ascii=False))
    print("  rota:", a.get("route"), "| abster:", a.get("abstain"))
    print(f"\n  truncated={usage.get('truncated')} dropped={usage.get('state_tokens_dropped')} "
          f"state_tokens={usage.get('state_tokens')}")
    return 0 if not usage.get("truncated") else 1


if __name__ == "__main__":
    sys.exit(main())
