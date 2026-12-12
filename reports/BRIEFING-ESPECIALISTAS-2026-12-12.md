# BRIEFING PARA ESPECIALISTAS — Spaceship Titanic
**Data:** 2026-12-12 · **Papel deste texto:** base factual para parecer externo
**Pedido:** sugestões para um salto de score. Leia a seção 9 antes de sugerir.

---

## 1. A competição, e a armadilha que define tudo

Spaceship Titanic (Kaggle, Getting Started, leaderboard rolante, prazo
inexistente). Binária: `Transported` (bool). Train 8.693 linhas × 14 colunas,
test 4.277 linhas × 13. Kaggle diz na página do LB: *"This leaderboard is
calculated with all of the test data"* — **não há private LB**. Submissões com
mais de 60 dias são invalidadas e saem do placar.

**Consequência dura:** iterar contra o LB aqui **é** vazamento de rótulo. Com
~8-10 submissões/dia sobre 4.277 linhas, e valor marginal de 1 linha =
1/4277 = 0,000234, testar variantes de 1-2 linhas é matematicamente trivial e
não requer modelo melhor. Por isso a medida de progresso deste projeto é
**sempre CV**, e o LB entra só como confirmação de direção já medida.

### O que o LB realmente contém (verificado hoje, `data/leaderboard/`)

| Rank | Time | Score | Submissões |
|---|---|---|---|
| 1 | CADang | 0,96539 | **1** |
| 2 | Andrei Calinescu | 0,93780 | 593 |
| 3 | kyes_12 | 0,85854 | 204 |
| 4 | wsthei | 0,84124 | 219 |
| 5 | halfbearhalfshark | 0,84054 | 63 |
| 6 | halfmanhalfbear | 0,84007 | 159 |

2.372 times com score > 0. Percentis: p50 = 0,80383 · p75 = 0,80780 ·
p90 = 0,81131 · p99 = 0,83002. Só **2 times** passam de 0,86.

**Teste estatístico do #1:** 0,96539 = 4.129/4.277 corretas (148 erradas). O
melhor score sustentado é 0,82183 (762 erradas). Se um modelo de acc p=0,81
tivesse que acertar ≥4.129 de 4.277:
`P(X ≥ 4129 | n=4277, p=0.81) = 2,216e-207` (~26σ).
O #1 tem **uma** submissão; quem itera 204/219/593 vezes está em 0,84-0,86.
**Leitura:** o #1 tem o gabarito, não o melhor modelo. O patamar 0,82-0,84 é o
real. Perseguir 0,90+ aqui não é quebrar um teto matemático — é engenharia
reversa de vazamento, e não transfere para capacidade de modelagem.

---

## 2. Estado quantitativo do nosso modelo

### 2.1 Baseline congelado e o que está submetido

| | ref | modelo | CV | LB |
|---|---|---|---|---|
| anterior | 59728767 | CatBoost seed 42 | 0,81541 | 0,80360 |
| **atual** | **59729746** | **CatBoost média de 5 seeds** | **0,81894** | **0,80617** |

Gap CV−LB: **−0,01277**. Antes do ensemble era −0,01181: o gap não fechou,
cresceu na mesma ordem do ganho — consistente com gap estrutural, não com
dependência do modelo.

Baseline documentado em `src/cv.py`: **0,80962 ± 0,00447** (seed 42, 5 folds),
tolerância de reprodução 0,001. MDE declarado do desenho: **0,005119**.

### 2.2 Teto medido (não estimado por opinião)

Com o OOF calibrado do CatBoost, `Σ max(p, 1−p)/n = 0,82248`. O modelo faz
0,81100: sobra **0,01148 de erro recuperável** com as features atuais. O erro
residual está concentrado na região difícil:

| região | n | acc | teto | erro irredutível |
|---|---|---|---|---|
| difícil (acordado E gastou) | 5.040 (58%) | 0,81905 | 0,82928 | ~860 linhas |
| fácil (CryoSleep ou gasto=0) | 3.653 (42%) | 0,79989 | 0,81309 | ~682 linhas |

### 2.3 O resultado novo que motivou este briefing (em execução)

TabPFN v3.5 **fine-tuned por dobra**, OOF honesto, T4 do Colab, `ctx=50.000`
com o fold inteiro, `epochs=30`, early stopping patience 8, sem subsample.

Seed 42, 5 dobras (VERIFICADO, run `20261212-170055-7a3a26`):

| dobra | acc | tempo |
|---|---|---|
| f0 | 0,82749 | 164 s |
| f1 | 0,81599 | 122 s |
| f2 | 0,83209 | 190 s |
| f3 | 0,83372 | 235 s |
| f4 | 0,82221 | 213 s |
| **OOF** | **0,82630** | — |

**delta vs CatBoost seed 42 (0,81100) = +0,01530 ≈ 3,0× o MDE.**

**CORREÇÃO DE MÉTODO (importante):** eu havia tratado `Σ max(p,1−p)/n = 0,82248`
como "teto de Bayes" (lição 60). **Está errado.** Com o OOF do fine-tune:
`Σ max(p,1−p)/n = 0,82335` mas a `acc` real = 0,82630. O fine-tune **superou o
próprio "teto"** em 0,00294. Logo esse estimador **não é teto** — ele mede "o
quanto um oráculo que confia nessas probabilidades acertaria", e subestima
quando as probabilidades estão mal calibradas. O que ele mede de fato é o teto
**do CatBoost** (0,82248), dado que o CatBoost é o melhor estimador de
probabilidade disponível. Não é teto do problema.

Consequência: não há evidência de "interação mágica"; há evidência de que o
GBDT satura e uma TFM fine-tuned vai além dele. Seeds 7 e 2024 em execução;
pareado Nadeau-Bengio pendente.

### 2.3b Blend CatBoost × TabPFN FT: testado e NEGATIVO

O blend entre famílias diferentes era o candidato natural, já que o blend
GBDT×GBDT falhou (Jaccard 0,51-0,68). Medido no OOF do seed 42:

| grandeza | valor |
|---|---|
| Jaccard de erro Cat×FT | 0,6465 |
| linhas onde ambos erram | 1.238 (14,24%) |
| linhas onde exatamente um erra | **677** (superfície real) |
| oráculo dos 2 (impossível) | 0,85759 |
| melhor peso w (FT) | **0,95** — curva monotônica até w=0,95 |
| ganho do blend vs FT puro | **+0,00000** |

**O blend não extrai as 677 linhas.** O peso ótimo é 0,95, ou seja, "use só o
FT". Regra condicional (usar FT só onde \|p−0,5\|>0,4): cobertura 46,8%, ganho
+0,00115 — abaixo do MDE. O CatBoost não acrescenta informação ao FT.
Nenhuma superfície de blend: o ganho tem de vir do FT melhorando sozinho.

### 2.3c O teto alcançável, com número (não com opinião)

| referência | valor | o que é |
|---|---|---|
| teto matemático do score | 1,00000 | acertar as 4.277 (trivial) |
| oráculo dos 2 modelos | 0,85759 | escolher por linha o melhor — exige o rótulo |
| **melhor acc real medida** | **0,82630** | TabPFN FT s42 |
| piso de erro por ruído de rótulo | 3,47%-4,76% | ~4% de erro confiante e estável (§3.3 da rodada anterior) |
| score máximo implicado pelo piso | **0,9653 - 0,9524** | 1 − piso |

**0,97 exige erro de 3,00% = 128 linhas erradas de 4.277.** O piso inferior
medido (3,47% = 148 linhas) já é **maior** que isso. Portanto 0,97 está
**abaixo do ruído de rótulo medido** deste dataset: nenhum modelo sobre estas
13 colunas chega lá. O caminho honesto é 0,84-0,86.

### 2.4 Custo e infraestrutura (verificado)

- GPU local RTX 3050 6 GB: **não cabe** o fold inteiro. Piso do modelo ~4,07 GiB;
  com 5.564 linhas estoura (`TabPFNCUDAOutOfMemoryError` **no fit**, não no
  predict). Subsampling derruba acc (0,80276 com 1.000 linhas; 0,77171 com 2.000).
- T4 16 GB (Colab via API): **cabe**, `ctx=50.000`, ~160-235 s por dobra.
- Kaggle GPU: cota batch presa por sessões interativas; consegui vaga após ~6 h
  de retry automático. Kernel v4 `QUEUED`.
- OAuth do Colab foi configurado hoje; runs 100% por API, sem clique humano.

---

## 3. As 24 features atuais

`src/features.py`, `BASELINE_GROUPS = [BASE, SPEND_LOG, TOTAL, CABIN_NUM,
CABIN_COUNT, POS]` → 16 colunas, 4 categóricas.

Famílias existentes: `HomePlanet`, `CryoSleep`, `Destination`, `Age`, `VIP`,
gastos por serviço (`RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, `VRDeck`),
log dos gastos, gasto total, zero-gasto, `Deck`/`Side`/`CabinNum` (de `Cabin`),
contagens de grupo (tamanho do grupo, nº de cabines, posição).

---

## 4. O que já foi testado e REFUTADO (não sugerir de novo sem mecanismo novo)

Desenho: 3 seeds × 5 folds, delta pareado por dobra, MDE 0,005119.
Fonte: `reports/rodada-2026-12-12-resultados.md`.

| caminho | mecanismo alegado | medido | veredito |
|---|---|---|---|
| LightGBM/XGBoost como diversidade | viés indutivo diferente | Jaccard de erro 0,51-0,68, mas blend **−0,00299** | sai |
| Logística + splines | fronteira suave | acc 0,7956-0,7965; oráculo 3 famílias 0,8781 | erro diferente, ganho não realizado |
| Blend nested (1 peso pré-reg.) | complementaridade | median −0,00100, weighted +0,00038, stack +0,00038, calib_avg −0,00265 | sai |
| GroupKFold (vazamento de grupo) | otimismo de CV | **−0,00046**, McNemar p 0,19-0,86 | refutado |
| Pooling hierárquico por GroupId | intercepto aleatório | concordância intra-grupo +5,4pp existe, GroupKFold não muda nada | sem superfície |
| Decodificação grupo-consistente | maioria do grupo corrige | 90 casos, maioria acerta **44%** | refutado |
| Bagging amplo de seeds | reduzir variância | **+0,00353**, flip 8,8%, LB +0,00257 | **ENTRA** |
| Auditoria de regras (Marte/Age, Europa/Cryo) | erro sistemático | +1/+2/+2 acertos = +0,00019 | abaixo do MDE |
| Pares conflitantes / LOO k-NN | estimar teto | 1-NN 0,659 / 3-NN 0,689 / 5-NN 0,707 | não ancora nada |
| Éter de features (24 grupos) | grupo novo informativo | **0/24** passaram do máximo esperado de nulo | nenhum entra |
| Mitra (TFM) | — | −0,02052, p=0,0022 | sai |
| TabICL (TFM) | — | −0,00698 | sai |
| Canais `PassengerId` + tokens de `Name` | info não explorada | PID +0,00035 (p=0,15), NAME −0,00077, BOTH −0,00188 (p=0,014); r(pid, y)=0,0215 | refutado |

**Vazamentos verificados como inexistentes:** 0 PassengerId em comum
train/test; 0 grupos em comum; 0 linhas do test idênticas a alguma do train;
cabine não vaza (teto LOO 0,5314). Ordem de coorte sozinha 0,5495, sobrenome
0,5314.

---

## 5. Três fatos estatísticos que restringem qualquer proposta

**(a) O portão usado estava abaixo da resolução.** SE pareado mediano 0,00122;
MDE80 (2,8×SE) com 15 unidades pareadas = **0,00341**. O portão de "+0,002 em
3/3 seeds" é 60% do MDE — o desenho **não detecta** efeito de +0,002. Todos os
vereditos "sai/inconclusivo" de 24 grupos carregam esse vício: a conclusão
correta é "o desenho não distingue", não "não há ganho". Unidades pareadas
necessárias para MDE80 = 0,002: **44** (~9 seeds × 5 folds).

**(b) "Melhor de N" é estatística de ordem.** Máximo esperado de 14 deltas
nulos com σ=0,00122 é **+0,00213**; o máximo observado entre os 14 grupos foi
+0,00138, e **nenhum** passou do esperado de puro nulo (0/14). Média −0,00475.
O "melhor grupo" não é o mais promissor; é o maior de 14 sorteios.

**(c) Piso de inconsistência rótulo-vs-modelo.** Treinando em metade dos
`GroupId` e predizendo a outra: ~**4%** das predições confiantes (p≤0,10 ou
≥0,90) estão erradas de forma **estável** (155/3800, CP95 [0,0347, 0,0476];
156/3914; 151/3862). Mais dados não consertam essas linhas — é ruído de rótulo.

---

## 6. O que sabemos sobre o erro residual

- Concordância intra-grupo: 0,5545 vs 0,5005 na permutação (excesso +5,4pp,
  200 permutações, p<0,005). Dependência real, **já codificada** nas features.
- Quase-duplicados: 79 pares, 17 conflitos (0,2152, CP95 [0,1306, 0,3220]) —
  **inconclusivo** por n<200. Não sustenta o "8-12% de ruído" que circula.
- Zona cinzenta: 15,3% das linhas OOF com p∈[0,40,0,60]. 14,6% do total.
- Entropia média 0,5429 bits/linha; 45,5% das linhas com p>0,9 ou p<0,1.

---

## 7. Onde o projeto acredita que está o espaço

**VERIFICADO:** (i) o GBDT satura em 0,815-0,822; (ii) TFMs **zero-shot**
(Mitra/TabICL) são piores; (iii) **TFM fine-tuned é +0,0153 no seed 42**, acima
do teto estimado do GBDT; (iv) o desenho de 3 seeds não resolve abaixo de
0,0034; (v) 24 grupos de features: nenhum passa do nulo.

**INFERIDO:** o erro residual é (i) ruído de rótulo (~4% piso estável) mais
(ii) interação que o GBDT não representa mas uma TFM fine-tuned pode. O caminho
aberto é computacionalmente caro e por isso não foi explorado antes.

---

## 8. Restrições do ambiente (para calibrar a proposta)

- GPU local: 6 GB — só inferência pequena; fine-tune do fold inteiro não cabe.
- Colab T4 via API: funciona; ~200 s/dobra; auto-resume por checkpoint; 3 runs.
- Kaggle: 2 sessões batch GPU, cota frequentemente presa; 8 submissões/dia.
- Dataset é minúsculo (8.693 × 14). Não há como "trazer mais dados": o sinal
  disponível é o que está nas 13 colunas.

---

## 9. O que queremos de vocês (e o padrão de rigor)

Já sabemos recusar ideia bonita: 14 caminhos morreram no portão, com delta
pareado medido. **Sugestão sem mecanismo testável e sem MDE declarado não
ajuda.** Para cada proposta, responda:

1. **Mecanismo:** por que isto captura sinal que CatBoost **e** TabPFN
   fine-tuned não capturam? Seja específico sobre a interação.
2. **Custo:** cabe em T4 16 GB? Quantas horas? Se exige >2 GPUs, diga.
3. **MDE:** qual efeito mínimo você espera, e com quantas seeds × folds ele é
   detectável? Abaixo de +0,0034 o desenho atual não distingue — se sua proposta
   vale +0,002, ela precisa de 9 seeds ou de outro desenho.
4. **Teste falsificador:** o que, medido, provaria a proposta errada? Não aceite
   "melhora a acurácia" como critério.
5. **Risco de vazamento:** como a proposta se comporta com GroupKFold e com o
   fato de o LB ser 100% do teste?

### Perguntas abertas que mais nos interessam

- **Q1.** O fine-tune superou o teto do GBDT (+0,0153, 1 seed). É interação real
  ou é o fine-tune se aproximando de uma função mais suave que o GBDT não
  representa? Que medição distingue as duas?
- **Q2.** Existe uma formulação do problema (mudança de representação,
  agrupamento, perda, calibração) que aumente a informação disponível **sem**
  vazar? O que já foi tentado está na seção 4.
- **Q3.** Se o erro está em ~4% de linhas com rótulo inconsistente, existe
  tratamento (label smoothing, aprendizado com ruído, reweighting por
  confiabilidade) que ganhe onde o bagging não ganhou? Qual o MDE disso?
- **Q4.** Qual é o teto de Bayes **estimável** aqui, e qual estimador seria
  honesto com n=8.693? O nosso (`Σ max(p,1−p)/n`) já foi superado uma vez.
- **Q5.** Se vocês tivessem 3 T4 por 6 horas, qual seria a **única** experiência
  que rodariam, e por quê?

---

## 10. Regras de trabalho do projeto (contexto cultural)

- Progresso se mede em **CV**, nunca em LB.
- Feature nova só entra com ablation em 3+ seeds (idealmente 9) e MDE declarado
  **antes** de ver o resultado.
- Report separa **VERIFICADO** (saiu de execução, com linha literal de saída) de
  **INFERIDO** (leitura sem medição própria).
- Nunca inventar número. Se não foi medido, diga "não medido".
- Precedência: `docs/DOSSIE-COMPETICAO.md` é a base factual; `docs/LICOES.md`
  tem 63 lições de erros já cometidos (não repetir).
