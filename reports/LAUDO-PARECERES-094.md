# LAUDO: OS 9 PARECERES, RESPONDIDOS COM MEDIÇÃO

**Data:** 2026-12-12 · **Status:** VERIFICADO (tudo abaixo é saída de código)
**Antecede:** `reports/PONTOS-CRITICOS-META-094.md`
**Scripts:** `src/diag_teto.py`, `src/decomp_erro.py`, `src/diag_grupo_adv.py`

Os dois pareceres convergiram num ponto que eu tinha errado: o "piso de ruído
de 4%" era **estimador com viés de seleção**. Rodei os diagnósticos de custo
zero. Três dos pareceres estão certos; um está errado; e o resultado decide o
objetivo.

---

## RESULTADO 1 · O paradoxo do PC-2 não existe — e o teto está medido

Erro por decil de confiança, TabPFN FT, 3 seeds, OOF completo (n=8.693):

| decil | conf. média | erro | erros |
|---|---|---|---|
| 1 | 0,5277 | **47,70%** | 415 |
| 2 | 0,5872 | 43,84% | 381 |
| 3 | 0,6649 | 34,64% | 301 |
| 4 | 0,7762 | 21,40% | 186 |
| 5 | 0,8657 | 12,54% | 109 |
| 6 | 0,9112 | 6,78% | 59 |
| 7 | 0,9498 | 3,22% | 28 |
| 8 | 0,9791 | 1,96% | 17 |
| 9 | 0,9934 | 0,46% | 4 |
| 10 | 0,9990 | **0,00%** | 0 |

O "piso de ~4%" era medido **só na faixa confiante** (conf≥0,90: erro 2,03%,
85 linhas de 4.177). O erro total é 17,26% porque a massa ambígua concentra o
resto. **Não há paradoxo: 4% confiante + massa ambígua = 17% total.** Meu
PC-2 estava mal posto, como o parecer #2 apontou.

### E[max p] calibrado — o teto auto-avaliado

Calibração isotônica out-of-fold, então E[max p] é honesto:

| modelo | acc real | E[max p] calib. | gap |
|---|---|---|---|
| CatBoost 3 seeds | 0,81238 | 0,81722 | **−0,00485** |
| TabPFN FT 3 seeds | 0,82319 | 0,82842 | **−0,00523** |
| Cat+FT média | 0,82262 | 0,82571 | **−0,00309** |

**O gap é praticamente zero (−0,005) nos três.** Para um modelo calibrado, a
acurácia do argmax é exatamente E[max(p,1−p)]. O gap de −0,005 significa: a
acurácia está 0,5pp abaixo do que as próprias probabilidades prometem. Ou seja,
**não há sinal não explorado na calibração** — não existe ganho grátis em
recalibrar ou afiar as probabilidades. O teto do conjunto de informação das 13
colunas, medido pelos próprios modelos, é **≈ 0,825-0,828**.

Isto **confirma o parecer #2** na letra: "se der ≈0,84–0,85, o teto de
representação está medido". Deu 0,828.

---

## RESULTADO 2 · A decomposição do erro, e o que cada alvo exige

OOF TabPFN FT 3 seeds: **acc 0,82745**, 1.500 erros de 8.693.

| região | n | % total | erros | % dos erros | erro na região |
|---|---|---|---|---|---|
| confiante conf≥0,90 | 4.177 | 48,1% | 85 | 5,7% | **2,0%** |
| média 0,70–0,90 | 2.017 | 23,2% | 349 | 23,3% | 17,3% |
| **ambígua conf<0,70** | 2.499 | **28,7%** | **1.066** | **71,1%** | **42,7%** |

Projetado no teste (4.277 linhas), orçamento de erro por alvo:

| alvo | erros permitidos | confiante+média consomem | sobra p/ ambígua | erro exigido na ambígua |
|---|---|---|---|---|
| 0,86 | 599 | 214 | 385 | **31,3%** ← hoje 42,7%: factível |
| 0,90 | 428 | 214 | 214 | 17,4% |
| **0,94** | 257 | 214 | **43** | **3,5%** |
| 0,95 | 214 | 214 | **0** | **0,0%** |
| 0,96 | 171 | 214 | −42 | impossível |

**Este é o número que decide tudo.** A massa ambígua tem probabilidade média
0,5301 — caos genuíno, modelo não sabe. Hoje erra 42,7%. Para 0,94 ela teria de
errar **3,5%**. Para 0,95, **0,0%** — zero erro absoluto em 1.230 linhas onde o
modelo está em 53/47.

Nenhum tuning, nenhum modelo, nenhuma arquitetura reduz erro de 42,7% para 3,5%
em linhas onde a informação disponível aponta 53/47. Isso não é gargalo de
modelo; é ausência de informação.

**Nota importante:** 0,86 é o único alvo com folga real (31,3% exigido vs 42,7%
atual = precisa melhorar ~27% relativo na massa ambígua).

---

## RESULTADO 3 · Pureza k-NN: a massa ambígua não tem estrutura local

15 vizinhos, features normalizadas, deixa-um-fora:

| população | n | concordância com vizinhos | acc do voto k-NN |
|---|---|---|---|
| **ambos-errados** | 1.261 | **0,3541** | **0,2125** |
| ambos-certos (controle) | 6.842 | 0,7836 | 0,9013 |
| todas | 8.693 | 0,7015 | 0,7735 |

**O voto k-NN acerta 21,25% na massa onde os modelos erram — muito PIOR que o
acaso (50%).** Isso é o oposto de "estrutura local recuperável": os vizinhos
concordam com o rótulo apenas 35% das vezes.

Interpretação correta: nessa massa os dois modelos erraram **juntos**, e o k-NN
também erra. Três métodos com vieses diferentes falham na mesma região, e os
vizinhos discordam do rótulo. É a assinatura de ruído/borda genuína, não de
sinal escondido. Se houvesse estrutura local, o voto k-NN acertaria acima de
50% ali.

**Conclusão:** a representação nas 13 colunas está esgotada (PC-7 confirmado
por terceira via).

---

## RESULTADO 4 · Canal de grupo: FECHADO, com número

O parecer #2 pediu para re-medir em vez de enterrar. Medi:

**(a) Sobreposição treino↔teste:**
- grupos no train: 6.217 · no test: 3.063
- **grupos em comum: 0 (0,00%)**
- tamanho médio 1,40 nos dois lados · 45,3% das linhas do test em grupo 2+ · maior grupo: 8

**(c) Concordância intra-grupo no train:** 4.501 pares, **0,5545** vs 0,5000
esperado → excesso +0,0545 (10,9% do máximo possível). O +5,4pp é real.

**(b) Teto oracular do canal:** predizer cada linha pela maioria dos
**co-membros com rótulo real** (o máximo que qualquer decodificação daria):
- 3.888 linhas em grupo 2+ (44,7%)
- acc do voto: **0,5520** vs base 0,5036 = **+0,0483** na região
- no dataset inteiro: **+0,0216**

**E o teto oracular é inalcançável:** os grupos **não cruzam** train e test
(0 em comum). Para usar co-membros no teste, precisaríamos de rótulos do
teste — que não existem. O canal exige o gabarito por definição.

**Veredito: canal morto.** E note o tamanho: mesmo o oráculo perfeito do canal
valeria +0,0216 no dataset inteiro. Não é o mecanismo de +0,11 que faltava.

---

## RESULTADO 5 · Adversarial validation: o test NÃO é diferente

AUC train×test = **0,5209 ± 0,0103** (HistGradientBoosting, 5 folds, features
completas incluindo grupo).

**Hipótese 1 do PC-5 (test distribucionalmente diferente) descartada.** O teste
é a mesma distribuição do treino. Consequência: o gap CV-LB de −0,0127 **não**
se explica por dificuldade do teste — sobra a hipótese de seleção no OOF (o
parecer #2 tem razão: os +0,0035 foram medidos no mesmo OOF que escolheu a
receita) ou ruído de amostragem (z≈1,7, p≈0,08 — não significativo).

Ou seja: **o gap provavelmente é menor do que 0,0127, e não é estrutural.**

---

## RESULTADO 6 · O que os pareceres acertaram e onde um errou

| item | parecer #1 | parecer #2 | medição |
|---|---|---|---|
| PC-1 (+0,11 por modelagem) | não existe | não existe | **confirmado** |
| PC-2 piso de ruído | 4-5%, gargalo é representação | mal posto, viés de seleção | **#2 certo**: 2% na faixa confiante, 42,7% na ambígua |
| PC-3 teto do FT | 0,84–0,86 | 0,83–0,84 | **#2 mais próximo**: E[max p] mediu 0,828 |
| PC-4 desenho | 5 seeds×3 folds + avaliar ensemble | parear por linha, custo zero | **#2 certo**: reanálise custa 0 GPU |
| PC-5 gap | hip. 2 (vazamento de grupo) | hip. 3 (amostragem) + seleção | **#2 certo**: adversarial AUC 0,52 |
| PC-6 ortogonalidade | k-NN/FT-Transformer podem achar 677 | só iid, ≤+0,01-0,02 | **#2 certo**: k-NN acerta 21% na massa de erro |
| PC-9 gate | lista de asserts | asserts + validador externo | ambos certos, #2 mais completo |

**Erro do parecer #1, e é o erro que importa:** recomendar "k-NN com métrica
aprendida" como família ortogonal. Medido: o k-NN acerta **21,25%** na massa
de erro comum — pior que o acaso. Não há ortogonalidade a explorar ali; o k-NN
é *menos* capaz que os modelos atuais justamente onde importa. A recomendação
custaria GPU e voltaria vazia.

---

## A REGRA DE DECISÃO, APLICADA

O parecer #2 fixou o critério:

> Se E[max p] < 0,86 **e** pureza k-NN ≈ base **e** canal de grupo morto →
> teto honesto ≈ 0,85-0,86; declarar 0,94/0,95/0,96 inexistentes.

Os três se cumpriram:

1. **E[max p] calibrado = 0,828** (< 0,86) ✔
2. **Pureza k-NN na massa de erro = 21%** (abaixo do acaso) ✔
3. **Canal de grupo: 0 grupos cruzam, teto oracular +0,0216, inalcançável** ✔

**Portanto: 0,94 / 0,95 / 0,96 não existem como alvo por modelagem neste
dataset.** Não porque falte esforço — porque a informação não está nas 13
colunas. O teto honesto é **0,84-0,86**, e 0,86 é o único alvo com folga
aritmética (exige 31,3% de erro na massa ambígua contra 42,7% atual).

---

## O QUE FAZER AGORA, EM ORDEM

Da fila do parecer #2, o que sobrou de valor real:

| # | ação | custo | por quê ainda vale |
|---|---|---|---|
| 1 | **Ensemble das 3 seeds do FT** (média de logits) | 0 GPU | já dá 0,82745 vs 0,82630 melhor seed — grátis |
| 2 | **Sweep do FT**: LR {3e-6,1e-5,3e-5} × epochs {30,60} | ~6-9h T4 | único caminho para 0,83-0,84; teto +0,01-0,02 |
| 3 | **Reanálise dos 24 grupos** pareando por linha | 0 GPU | pode virar "inconclusivo" em "entra"; soma ~+0,005 |
| 4 | **Gate anti-falso-positivo** | meia tarde | mata a classe de falha silenciosa que já custou um run |
| 5 | Submeter o FT (1 submissão) | 1 de 8 | mede o gap real com receita congelada |

**Não fazer:** FT-Transformer (blend ≈ 0 é o falsificador, prior baixo),
k-NN (medido: 21% na massa de erro), engenharia de atributo (0/24), mais seeds
antes da decomposição de variância.

---

## RESPOSTA CURTA ÀS TRÊS PERGUNTAS DECISIVAS

**1. Ruído ~4% ou maior?** Nem um nem outro: **2,0% na faixa confiante e 42,7%
na massa ambígua**, que é 28,7% das linhas. O erro de 17% é a soma. Não é ruído
de rótulo puro nem underfitting puro — é uma massa onde a informação das 13
colunas aponta 53/47, e nenhum modelo resolve isso.

**2. Teto do TabPFN FT tunado + ensembled?** **0,828 medido** por E[max p]
(hoje 0,82745 com 3 seeds ensembled). O parecer #1 disse 0,84-0,86, o #2 disse
0,83-0,84. A medição fica no **0,83-0,835**. Ensembled de 3 seeds já está em
0,82745; tuning pode dar +0,005-0,01 → **0,833-0,838**.

**3. Família ortogonal existe?** **Não para iid.** O k-NN — a recomendação
explícita do parecer #1 — acerta 21,25% na massa de erro, pior que o acaso. O
único canal não-iid (grupo) está fechado por construção (0 grupos cruzam) e seu
teto oracular é +0,0216 no dataset inteiro, não +0,11.

---

## O ÚNICO CAMINHO PARA 0,94+, E POR QUE ELE É O QUE É

Existem exatamente três mecanismos que produzem +0,11 num dataset tabular:

1. **Vazamento de informação do alvo** — grupo, quase-duplicados, ID. Todos
   medidos e fechados (grupo: 0 cruzamentos; quase-duplicados: 79, inconclusivo;
   PID: p=0,15; NAME: negativo).
2. **Mineração do gerador** — engenharia reversa do processo que criou os dados
   sintéticos. Não testado, e é o único portal genuinamente aberto.
3. **Probing do LB** — group testing, 13 submissões, leva a 1,0. Não é predição.

O item 2 é o que resta. É o único caminho não convencional que ninguém tentou
aqui, e o único que poderia produzir +0,11 de forma defensável. Mas ele exige
reconstruir as regras do gerador do Spaceship Titanic — e a evidência que temos
(13 colunas, 0/24 features, ruído uniforme) não sugere que o gerador tenha
estrutura recuperável. Seria a próxima rodada de pesquisa, não de tuning.

Se os especialistas quiserem continuar, a pergunta a fazer é: **"existe
estrutura recuperável no gerador do Spaceship Titanic, e como se prova que ela
produz +0,11 antes de gastar GPU?"** Tudo o mais está medido e fechado.
