# Rodada de fechamento — 2026-12-12

Escopo: executar o portão dos dois pareceres, medir o que faltava (ruído de rótulo,
dependência intra-grupo, poder do desenho) e fechar a submissão com o único ganho
que passou. **LB não foi usado para decidir nada**: entrou uma vez, no fim, para
confirmar a direção do efeito já medido em CV.

Convenção: **VERIFICADO** = saiu de execução neste repo, com arquivo de saída.
**INFERIDO** = leitura minha ou de parecer, sem medição própria.

---

## 1. O que foi submetido

| | ref | modelo | CV | LB |
|---|---|---|---|---|
| anterior | 59728767 | CatBoost seed 42 | 0.81541 | 0.80360 |
| **atual** | **59729746** | **CatBoost média de 5 seeds** | **0.81894** (0.81541 + 0.00353) | **0.80617** |

VERIFICADO (literal): `59729746 ... SubmissionStatus.COMPLETE  0.80617`

Gap CV-LB agora: -0.01277. Antes: -0.01181. O gap **não fechou** — cresceu na
mesma ordem do ganho, o que é consistente com o gap ser estrutural e não
dependente do modelo.

---

## 2. O único ganho que passou no portão: média de seeds

VERIFICADO — `reports/stack_probe.json`, bloco `seed_average`: deltas pareados
+0.0046 / +0.00161 / +0.00437 por seed, **média +0.00353**, positivo em 3/3 seeds
e em 11/15 dobras; cada linha predita por modelos que não a viram, então a
estimativa é conservadora.

Mecanismo medido, não suposto: **8.8% das linhas trocam de classe entre as 3
seeds** (pares: 5.52% / 6.35% / 5.68%). O parecer usou "<2%" como critério de
"bagging não tem onde atuar"; o valor real é 4× isso. No test, o ensemble de 5
seeds tem flip rate **8.04%** e unanimidade 91.96% (`reports/submission.json`).

Confirmação no LB: +0.00257 (0.80360 → 0.80617), mesma ordem e mesmo sinal.
**Mas o LB sozinho não prova nada**: com n=4277 e p≈0.806, o erro de amostragem
do LB é 0.00605, então qualquer diferença abaixo de ~0.012 é indistinguível.
A evidência é o OOF pareado; o LB só confirma a direção.

---

## 3. Ruído de rótulo e dependência de grupo — `reports/noise_probe.json`

### 3.1 Concordância intra-grupo: existe e é grande

VERIFICADO: 4501 pares do mesmo GroupId, fração de pares com o mesmo rótulo
**0.5545**, contra **0.5005** na permutação (200 permutações, IC95 [0.4861,
0.5173]). Excesso **+0.0541**, p < 0.005 (nenhuma das 200 permutações alcançou o
observado).

Leitura: grupos compartilham destino além do acaso. **Isto não é vazamento do
StratifiedKFold**, e a prova é a outra metade da medição: GroupKFold − Stratified
= [-0.00357, +0.00058, +0.00161], média **-0.00046**, IC95 contendo zero nas 3
seeds, McNemar p 0.1921/0.8579/0.5649 (`reports/groupkfold_probe.json`). Ou seja:
a dependência intra-grupo é real e **já está codificada nas features** (cabine,
deck, side, CryoSleep, gasto e contagens de grupo são compartilhados por
construção). Havia fumo; não havia fogo.

Consequência para o gap: a hipótese "otimismo de CV por fatiar grupos" **não se
sustenta** — era a aposta principal de um dos pareceres ("-0.0076 em 1 seed,
direção certa"). Medido com o mesmo modelo e as mesmas linhas, o efeito é zero.

### 3.2 Quase-duplicados: inconclusivo, e é assim que fica

VERIFICADO: 79 pares com categóricas idênticas e |ΔAge|≤1, |ΔTotalSpend|≤0.5%,
CabinNum idêntico; **17 conflitos** (rótulos diferentes) = 0.2152, Clopper-Pearson
95% **[0.1306, 0.3220]** — 19 pontos de largura.

n=79 < 200: pela regra do próprio parecer e pela lição 22, isto é **inconclusivo**,
não "21.5% de ruído de rótulo". Não sustenta o "8-12% de ruído" que aparece nos
dois pareceres nem o ">15% de pares conflitantes" do critério de parada.

### 3.3 Metades disjuntas por GroupId: piso de inconsistência

VERIFICADO — treina em A, prediz B e vice-versa (CatBoost, mesmos hiperparâmetros):

| seed | acc | confiantes (p≤.10 ou ≥.90) | confiante-e-errado | taxa (CP95) |
|---|---|---|---|---|
| 42 | 0.80939 | 3800 | 155 | 0.0408 [0.0347, 0.0476] |
| 7 | 0.80571 | 3914 | 156 | 0.0399 |
| 2024 | 0.80651 | 3862 | 151 | 0.0391 |

**~4% das predições confiantes estão erradas de forma estável** quando o modelo
nunca viu metade dos grupos. Isso é piso de inconsistência rótulo-vs-modelo, não
teto de Bayes: diz que retreinar com mais dados não conserta essas 155 linhas.

### 3.4 Decodificação grupo-consistente: refutada por falta de superfície

VERIFICADO: 1327 linhas OOF com p ∈ [0.40, 0.60] (15.3%); destas, **90** estão em
grupos com ≥2 companheiros confiantes na mesma classe. A regra da maioria
acertaria **40 de 90 (44%)** — pior que moeda. Não precisa de teste nested: a
regra não paga o próprio custo em nenhum cenário de peso. Caminho b2 fechado.

---

## 4. O achado que muda o processo: o portão estava abaixo da resolução

VERIFICADO sobre os 14 grupos de `reports/ablation.csv`:

- SE pareado mediano: **0.00122**
- MDE80 (2.8 × SE) com 15 unidades pareadas: **0.00341**
- unidades pareadas necessárias para MDE80 = 0.002: **44** (~9 seeds × 5 folds)

O portão "+0.002 em 3/3 seeds" é **60% do MDE**. Um efeito de +0.002 não é
detectável nesse desenho: o teste devolve "não significativo" mesmo quando o
efeito existe. Todos os vereditos "sai/inconclusivo" de 24 grupos carregam esse
vício — a conclusão correta não é "não há ganho", é **"o desenho não distingue"**.

Isto está registrado como lição 16. A consequência prática: qualquer nova
hipótese que valha +0.002 precisa de ~9 seeds, ou de outro desenho, não de mais
uma rodada de 3 seeds.

## 5. E o "melhor de N" é estatística de ordem

VERIFICADO: máximo esperado de 14 deltas nulos com σ=0.00122 é **+0.00213**; o
máximo observado entre os 14 grupos é **+0.00138**, e **nenhum** delta passou do
máximo esperado de puro nulo (0/14). Só 5 de 14 foram positivos; média -0.00475.

Ou seja: a tabela de ablation inteira é compatível com efeito zero em todo lugar.
O "melhor grupo" não é o mais promissor — é o maior de 14 sorteios. Lição 17.

---

## 6. O que o projeto VQCC (`~/prevoo-vqcc`) empresta

Não empresta nada de circuito quântico. Empresta três disciplinas estatísticas, e
as três mudaram decisão aqui:

1. **Mesma amostra para comparar dois sistemas** (lá: mesmo salt/seed de
   `SHA-256`, porque o score é uma amostragem e não propriedade do arquivo).
   Aqui: delta pareado por dobra. Sem isso o SE seria 0.00203 (3× maior) e o MDE
   passaria de 0.0057 — nada teria sido decidível.
2. **Clopper-Pearson em vez de proporção pontual** (lá: `eps_plus` com zero erros
   reais já reprova abaixo de 1375 shots). Aqui: os 17/79 dos quase-duplicados e
   os 155/3800 confiante-e-errado só têm sentido com o limite superior.
3. **Máximo é estatística de ordem, não defeito** (lá: `x=484` parecia bug, era o
   máximo de 3.1M amostras). Aqui: item 5 acima — o melhor de 24 grupos é o
   máximo de 24 nulos, e o valor esperado disso é positivo.
4. Bônus de aritmética: valor marginal de 1 linha no LB = 1/4277 = 0.000234. O
   ganho de +0.00257 do ensemble = **11 linhas**. É esse o tamanho do que se
   disputa agora.

O que **não** vale trazer: síntese de circuitos, contagem de Toffoli, preço de
`eps`. Domínios distintos.

---

## 7. Estado dos caminhos propostos pelos pareceres

| caminho | mecanismo alegado | medido | veredito |
|---|---|---|---|
| LightGBM/XGBoost como diversidade | viés indutivo diferente | Jaccard de erro 0.51–0.68 (medido: 0.5121–0.6774), mas blend -0.00299 | sai |
| Logística + splines | fronteira suave vs escada | acc 0.7956/0.7965/0.7963; oráculo das 3 famílias 0.8781 (o par cat×logit 0.865 é INFERIDO do parecer, não reconferido) | erro diferente, ganho não realizado |
| Blend nested 1 peso pré-registrado | complementaridade | median -0.00100, weighted +0.00038, stack +0.00038, calib_avg -0.00265 | sai (LIÇÃO: oráculo alto ≠ ganho realizável) |
| GroupKFold (vazamento de grupo) | otimismo de CV | -0.00046, McNemar p 0.19–0.86 | refutado |
| Pooling hierárquico por GroupId | intercepto aleatório | concordância intra-grupo +5.4pp existe, mas GroupKFold não muda nada | sem superfície |
| Decodificação grupo-consistente | maioria do grupo corrige | 90 casos, maioria acerta 44% | refutado |
| Bagging amplo de seeds | reduzir variância de fronteira | +0.00353, flip 8.8%, LB +0.00257 | **entra** |
| Auditoria das regras (Marte/Age, Europa/Cryo) | erro sistemático barato | +1/+2/+2 acertos = +0.00019 | fora (abaixo do MDE) |
| Pares conflitantes / LOO k=1 | estimar teto | 1-NN = 0.659, 3-NN 0.689, 5-NN 0.707; n=79 inconclusivo | estimador não ancora nada |

---

## 8. Onde isto deixa a pergunta "teto vs ruído"

**VERIFICADO:**
- dependência intra-grupo existe (+5.4pp) e não é vazamento de CV (-0.00046);
- ~4% de erro confiante estável com 50% dos grupos ausentes;
- 24 grupos de features: nenhum acima do máximo esperado de nulo;
- 3 famílias de modelo: erro diferente (Jaccard 0.51–0.68), blend nulo;
- o portão de +0.002 era 60% do MDE do desenho.

**INFERIDO:** o teto operacional desta formulação está entre 0.815 e 0.822. O
restante do erro é (i) ruído de rótulo — não quantificado, e o n disponível não
quantifica — mais (ii) interação que nenhuma das famílias testadas representa.
Com um desenho de 9 seeds, uma hipótese nova de +0.003 seria decidível; com 3
seeds, não é.

## 9. Próximo passo único, se houver

Não rodar nada de 3 seeds. Se houver hipótese nova, rodar **9 seeds × 5 folds**
(44 unidades pareadas) contra o baseline de 5 seeds agora congelado, com MDE
declarado antes de olhar o resultado. Sem isso, o resultado será outra vez
indistinguível de zero por construção.
