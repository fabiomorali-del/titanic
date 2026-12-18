# Plano de lotes — medido, não estimado

**Data:** 2026-12-18
**Status:** a estratégia "acumular candidatos ao longo de dias e submeter o máximo"
foi **medida e não compra o corte**. Este documento registra o número, não a
opinião.

## O que era a hipótese

A lição 344 mostrou que o campo do LB é reproduzido por "máximo de N candidatos":
`P(score > 0,82604)` cresce de 0,005 (nsub 1–5) para 0,692 (nsub 101–300). Se os
top-10 chegam lá por seleção, então acumular submissões deveria funcionar para nós.

## O que foi medido

47 candidatos reais (13 membros do bundle `snaykey` × 5 seeds), todos com OOF honesto.

Simulação: metade A do treino escolhe os top-k por acurácia OOF; metade B mede.
200 repetições.

| k | E[acc em B] | P(acc_B ≥ 0,83867) |
|---|---|---|
| 1 | 0,82716 | 0,000 |
| 2 | 0,82773 | 0,005 |
| 3 | 0,82868 | 0,005 |
| 5 | 0,82960 | 0,020 |
| 10 | 0,83034 | 0,015 |
| 20 | 0,83156 | 0,030 |
| 40 | 0,83246 | 0,025 |
| 65 | 0,83225 | 0,035 |

Escolhendo **1 por OOF** (o que de fato temos): `E[acc_B] = 0,82695 ± 0,00371`,
`P(≥ 0,83867) = 0,0000`.

Busca gulosa (otimista — vê o OOF inteiro): melhor single 0,82998, melhor blend
de 8 = **0,83182**. Contra o OOF do artefato (0,831128), não há ganho.

## Por que falha

Os 47 candidatos são **clones**. Discordância par a par média **0,0545**
(máx. 0,0875) contra **0,29** se os erros fossem independentes.

O máximo de N clones converge para o mesmo limite. Acumular N não move o máximo.

## O que o pool tem, e o que falta

Oráculo linha-a-linha: **0,917175** (7973/8693 linhas em que algum candidato
acerta). Por membro, 5 seeds: 0,849 a 0,889 — todos acima do corte.

**A informação existe no pool. O que não existe é um seletor honesto que a cose.**
Sem rótulo de teste, escolher por OOF rende 0,827–0,832; a distância até o oráculo
(+0,085) é exatamente a informação que não temos.

## Consequência para a estratégia

- **Não** vale gastar cotas acumulando lotes de candidatos correlacionados.
- A única alavanca que resta é da lição 344: candidatos **fortes E com spread**.
- O teste dessa alavanca (features ablacionadas + famílias distintas, medindo
  discordância e max-de-N) está em `docs/LICOES.md` na lição que o registra.

## Regra de operação que fica

Antes de submeter um lote, medir duas coisas — e só gastar cota se ambas passarem:

1. **discordância** entre os candidatos do lote ≥ ~0,15 (metade do valor
   independente). Abaixo disso, o lote é um clone e o máximo não sobe.
2. **max-de-N em OOF** acima de 0,831128 (o artefato) por mais que o ruído
   entre seeds.

Se (1) falhar, não há razão para gastar cota: o máximo de clones não muda.
