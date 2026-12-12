# PONTOS CRÍTICOS PARA ALCANÇAR 0,94 / 0,95 / 0,96
**Data:** 2026-12-12 · **Substitui/complementa:** `reports/BRIEFING-ESPECIALISTAS-2026-12-12.md`
**Natureza:** lista de obstáculos, cada um com medição e pergunta aberta para parecer

---

## 0. O ALVO EM LINHAS (converter o score torna tudo decidível)

Test = 4.277 linhas. 1 linha = 0,000234.

| alvo | acertos | erros permitidos | taxa de erro |
|---|---|---|---|
| 0,82630 (hoje, FT s42) | 3.534 | 743 | 17,37% |
| 0,84 | 3.593 | 684 | 16,0% |
| 0,86 | 3.678 | 599 | 14,0% |
| **0,94** | 4.020 | **257** | 6,00% |
| **0,95** | 4.063 | **214** | 5,00% |
| **0,96** | 4.106 | **171** | 4,00% |
| 0,97 | 4.149 | 128 | 3,00% |

**Piso de erro por ruído de rótulo medido: 3,47%-4,76% (148-204 linhas).**
Fonte: treinar em metade dos `GroupId`, predizer a outra — 155/3800, 156/3914,
151/3862 ficaram erradas de forma **estável** entre as três seeds
(`reports/rodada-2026-12-12-resultados.md` §3.3).

**Consequência:** 0,94 (6,0%) e 0,95 (5,0%) ficam **acima** do piso → alvos
legítimos. 0,96 (4,0%) está **em cima** do piso → no limite. 0,97 (3,0%) está
**abaixo** → impossível sem vazamento.

---

## PC-1 · A lacuna de 0,114 até 0,94 e de onde viria

**Situação.** Melhor real medido: 0,82630 (TabPFN FT s42, OOF). Necessário para
0,94: 0,94. Lacuna: **0,1137** (486 linhas).

**Para calibrar a escala do que se pede:** cada 0,01 = 43 linhas. O ganho deste
projeto em 63 lições, 24 grupos de features, 3 famílias de modelo e 14 caminhos
refutados foi **+0,0153** (fine-tune do TabPFN). Chegar a 0,94 exige **7,4×**
esse ganho.

**Pergunta para o parecer.** Existe algum mecanismo conhecido que produza
+0,11 em um dataset tabular de 13 colunas com ~4% de ruído de rótulo, sem usar
o gabarito? Se sim, qual a evidência publicada de que funciona nessas condições?
Se não existe tal mecanismo, esse é o ponto mais importante deste documento e
todos os outros caem.

---

## PC-2 · O piso de ruído de rótulo pode estar subestimado — ou não

**Situação.** O piso de ~4% vem de um experimento específico: split por
`GroupId`, 3 seeds, só predições confiantes. O intervalo CP95 é largo
[3,47%, 4,76%]. A estimativa de ruído por quase-duplicados (17/79 = 21,5%)
tem n=79 → **inconclusivo** por regra própria (n<200).

**O paradoxo que ninguém resolveu:** o piso de erro estável (4%) e o teto de
acurácia dos modelos (0,826) são medições diferentes e não fecham entre si —
0,826 implica 17% de erro, muito acima de 4% de ruído. Ou seja: **a maior parte
do erro não é ruído de rótulo, é incapacidade do modelo.** Isso reabre espaço
que eu tinha dado como fechado.

**Pergunta para o parecer.** Qual é o estimador correto de ruído de rótulo
aqui? O `n` disponível (8.693, 79 quase-duplicados, 4.501 pares de grupo)
permite algum estimador com intervalo estreito o bastante para decidir se o
teto é 0,94 ou 0,86? Se o ruído é só ~4%, então 0,94 é tecnicamente possível
e o gargalo é representação, não ruído.

---

## PC-3 · O fine-tune do TabPFN é o único mecanismo vivo — e está subexplorado

**Situação VERIFICADA.** TabPFN v3.5 fine-tuned por dobra, T4, `ctx=50.000`,
fold inteiro sem subsample:

| seed | OOF |
|---|---|
| 42 | 0,82630 |
| 7 | 0,82469 |
| 2024 | em execução |

Contra CatBoost 0,81100 → **+0,0153** (≈3× o MDE). Consistente entre seeds
(desvio 0,0016).

**O que nunca foi explorado** (tudo receita default):
- `epochs=30` com `patience=8` — o loss ainda caía no epoch 30? Ninguém olhou.
- `learning_rate=1e-5` — default. Não foi varrido.
- `validation_split_ratio=0.2` — 20% do fold vai para validação antecipada;
  0,1 daria mais dado de treino.
- `n_estimators_final_inference` — default; mais estimadores pode calibrar melhor.
- **ensemble de seeds do FT** — fizemos para CatBoost e rendeu +0,00353; nunca
  para o FT, que tem variância de seed maior (0,8263 vs 0,8247).
- `use_activation_checkpointing`, batch size, warmup — nunca tocados.
- Pré-processamento específico de TFM (normalização por quantil, ordinal
  encoding das categóricas) — usamos o mesmo prep do CatBoost.

**Pergunta para o parecer.** Qual é a ordem de varredura de maior retorno por
hora de GPU? E qual o teto plausível de um FT bem tunado + ensembled sobre 8.693
linhas — 0,83? 0,85? Qual a referência publicada de TabPFN fine-tuned em dataset
deste tamanho?

---

## PC-4 · O desenho estatístico não distingue nada abaixo de 0,0034

**Situação VERIFICADA.** SE pareado mediano 0,00122. Com 15 unidades pareadas
(3 seeds × 5 folds), MDE80 = **0,00341**. O portão histórico de "+0,002 em 3/3
seeds" era 60% do MDE — **todos** os vereditos "sai/inconclusivo" da tabela de
24 grupos carregam esse vício. Para MDE80 = 0,002 são necessárias **44 unidades
pareadas** (~9 seeds × 5 folds).

**Impacto no plano:** empilhar ganhos incrementais de +0,002 (o caminho realista
de 0,826 → 0,94) é **indistinguível de zero** no desenho atual. Não é que os
ganhos não existam — é que não conseguimos medi-los como positivos.

**Pergunta para o parecer.** Qual desenho alternativo maximiza poder com o
orçamento de GPU disponível? Opções: (a) 9 seeds × 5 folds; (b) 15 seeds × 1
fold com variância conhecida; (c) bootstrap de folds; (d) pareamento por linha
(5.000+ unidades) em vez de por dobra; (e) aceitar MDE alto e só perseguir
ganhos > 0,01. Qual dá mais informação por hora de T4?

---

## PC-5 · O gap CV-LB de -0,0127 não fecha e não sabemos por quê

**Situação VERIFICADA.** CatBoost 5 seeds: CV 0,81894 → LB 0,80617. Gap
**-0,01277**. Antes: CV 0,81541 → LB 0,80360, gap -0,01181. O gap **cresceu na
mesma ordem do ganho**.

**Três hipóteses, nenhuma testada:**
1. O teste é sistematicamente mais difícil que o train (distribuição diferente).
2. O OOF é otimista porque grupos atravessam dobras (GroupKFold deu -0,00046,
   então esta hipótese está enfraquecida, mas não descartada para o FT).
3. Ruído de amostragem: com n=4.277 e p≈0,81, o erro padrão do LB é 0,00605.

**Impacto direto na meta:** se o gap de -0,0127 é estrutural, então **0,94 em CV
equivale a 0,9273 no LB**. A meta precisa ser definida em CV com a conversão
explícita, senão perseguimos um número no lugar errado.

**Pergunta para o parecer.** Como distinguir as três hipóteses com o que
temos? Um único teste barato que eu possa rodar resolve? E: qual é o estimador
honesto do score no test a partir do OOF?

---

## PC-6 · Não existe segundo mecanismo: um só eixo não se empilha

**Situação.** Em 14 caminhos testados, **um** entrou (bagging de seeds,
+0,00353). O segundo melhor mecanismo vivo é o FT (+0,0153). Todos os blends
falharam: GBDT×GBDT (Jaccard 0,51-0,68, delta negativo) e **GBDT×TFM FT
(Jaccard 0,6465, peso ótimo 0,95, ganho +0,00000)**.

Isso significa que o CatBoost não tem **nenhuma** informação marginal sobre o
FT. Todo o ganho futuro tem de vir de o FT melhorar sozinho, ou de um terceiro
mecanismo ainda não identificado.

**Pergunta para o parecer.** Qual família de modelo é **ortogonal** ao TabPFN
fine-tuned neste dataset? O oráculo Cat×FT é 0,85759 com 677 linhas de
superfície — existe algum modelo que alcance parte dessas 677? Candidatos não
testados: redes neurais tabulares (FT-Transformer, MLP com embeddings), k-NN
com métrica aprendida, modelos de mistura (GMM bayesiano), stacking com
meta-features.

---

## PC-7 · O problema da representação: 13 colunas não mudaram

**Situação VERIFICADA.** 24 grupos de features testados — **0 de 24** passaram
do máximo esperado de nulo (máximo esperado +0,00213, máximo observado
+0,00138). `PassengerId` e tokens de `Name`: refutados (r=0,0215).

**Nenhuma feature nova entrou no modelo em toda a história do projeto.**

**Pergunta para o parecer.** Existe representação alternativa das 13 colunas
originais que não seja "adicionar feature de engenharia"? Especificamente:
- encoding ordinal das categóricas para TFM (vs inteiro) muda algo?
- tratar gastos como composição (proporções, CLR) em vez de magnitude?
- `Cabin` como estrutura hierárquica (deck/side/num) com embeddings?
- interações de ordem alta que o GBDT não constrói e a TFM pode?
- o próprio TabPFN aceita `feature_shift_augmentation`/`preprocessing` — testamos?

---

## PC-8 · O Kaggle está na fila há 1h e a cota é frágil

**Situação.** Kernel v4 `QUEUED` (não rodando). A conta tem 2 sessões batch GPU
e a cota ficou presa ~6 h hoje. 8 submissões/dia restantes.

**Risco para o plano:** o caminho de 9 seeds × 5 folds = 45 dobras ≈ 2,5 h de
T4. Se depender de uma única vaga, o plano trava. Precisa de paralelização ou
de fila gerenciada.

**Pergunta para o parecer.** Como paralelizar 45 dobras em múltiplas T4 sem
perder o pareamento estatístico? Existe forma de rodar folds independentes em
máquinas diferentes e recompor o OOF sem inviabilizar o teste pareado?

---

## PC-9 · O modo de falha silencioso já custou um experimento inteiro

**Situação VERIFICADA.** O primeiro run do Colab terminou com `exit 0`,
`state: succeeded`, 15/15 steps — e **o braço TabPFN não rodou** (`token=False`).
Só o CatBoost executou. Um relatório automático teria declarado sucesso.

**Risco:** qualquer novo experimento pode "passar" sem executar o que importa.

**Pergunta para o parecer.** Qual é o conjunto mínimo de invariantes que um run
precisa satisfazer para não ser falso positivo? (ex.: `has_token == true`,
`per_seed` não vazio, `delta != 0`, nº de dobras == esperado). Isso deveria ser
gate automático, não inspeção humana.

---

## Resumo executivo: os 3 pontos que decidem

Se o parecer só puder responder três coisas:

1. **O ruído de rótulo é ~4% ou é maior?** Se for ~4%, 0,94 é possível e o
   gargalo é representação (PC-7). Se for >10%, 0,94 é impossível e a meta
   correta é 0,86. Este é o ponto que define se o objetivo existe.

2. **Qual o teto de um TabPFN fine-tuned bem tunado e ensembled neste dataset?**
   É o único mecanismo vivo. Se o teto dele for 0,84, a meta de 0,94 exige um
   mecanismo que ainda não identificamos.

3. **Existe família de modelo ortogonal ao TabPFN FT aqui?** O blend atual tem
   ganho zero, então ou aparece um mecanismo novo ou todo o ganho tem de vir de
   um único eixo — e um eixo só não entrega 7,4× o ganho histórico.

---

## Apêndice: o que NÃO sugerir (já medido e refutado)

Blend GBDT×GBDT (−0,00299) · blend GBDT×TFM FT (+0,00000) · logística+splines ·
blend nested (median −0,00100) · GroupKFold (−0,00046) · pooling hierárquico ·
decodificação grupo-consistente (44% de acerto) · Mitra (−0,02052) · TabICL
(−0,00698) · `PassengerId`/`Name` (+0,00035/−0,00077) · 24 grupos de features
(0/24) · **transdução por coorte — 4 formulações, melhor peso 0,00 em todas**
(média de prob, média em logit, label spreading, push nas ambíguas).

Para cada sugestão nova, responder: **mecanismo** (por que CatBoost E TabPFN FT
não capturam), **custo** (cabe em T4 16 GB? horas?), **MDE** (que efeito mínimo,
detectável com quantas seeds?), **falsificador** (o que, medido, prova que está
errado), **risco de vazamento** (como se comporta com GroupKFold).
