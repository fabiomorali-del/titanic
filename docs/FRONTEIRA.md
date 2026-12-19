# A fronteira do corte — o que o número exige

**Data:** 2026-12-18 · **RETIFICADO em 2026-12-18 (lições 390-391)**
**Conclusão corrigida:** o gargalo **não** é mu. Com o nosso mu de LB (0,8235)
o corte é atingível se a **correlação entre erros** cair para ρ ≤ 0,27. O pool
medido tem ρ = 0,59–0,93. A versão original deste documento concluía "gargalo é
mu" porque randomizava linhas ambíguas (o que derruba mu) em vez de perguntar
quanto de descorrelação o mu atual já exige. A seção "Por que spread não
resolve" continua válida para *randomização*; ela não vale para *descorrelação*.
Números medidos, não estimados.

## A conta correta (ρ, não mu)

> **RETIFICAÇÃO 2026-12-19 (lição 416): a fórmula abaixo estava errada.**
> `ρ = 1 − (sd_entre/sd_binomial)²` **só é válida quando var(mu)=0**, isto é,
> quando todos os candidatos têm a mesma qualidade e a dispersão observada é
> só ruído de amostragem. Neste projeto **não é o caso**: a sd entre os 47
> candidatos reais é 0,00491, *maior* que o sigma binomial 0,00402, e a
> fórmula devolve **ρ = −0,49** — impossível. Decompondo a variância de
> verdade (`sd_entre² = var(mu) + sigma_amost²`):
> ```
> sigma_amost (bootstrap de linhas, modelo fixo) = 0.00403  (razão 1.003 vs binomial)
> sigma_amost (bootstrap de GRUPOS)              = 0.00419
> sd_entre (47 candidatos)                       = 0.00491
> var(mu) = sd_entre² - sigma_amost²             -> sd(mu) = 0.00282
> ```
> Ou seja: **a dispersão entre candidatos é sobretudo qualidade de modelo
> (sd 0,0028), não ruído.** O ρ relevante é a **correlação entre vetores de
> erro**, medida diretamente (abaixo), não inferida de sd_entre.

`ρ` medido diretamente = `corr(err_i, err_j)`, com `err = (pred != y)`.

| par medido | ρ (corr de erro) |
|---|---|
| artefato × tp35_ft_long_ne2 | 0,868 |
| artefato × tp35_ftrefit | 0,855 |
| artefato × tp35_ft | 0,845 |
| artefato × tp35_a1_ctx | 0,828 |
| artefato × kumo_m | 0,814 |
| artefato × tabicl2 | 0,751 |
| **artefato × MLP** | **0,560 (o mínimo)** |

Média dos 171 pares entre 19 modelos: **0,80**; mínimo **0,560** (artefato×MLP).
**Nenhum par chega a 0,27** — o valor que a conta antiga pedia. O piso de ρ da
família é ~0,56, e é o que existe.

Simulação com N=600 (2 meses de cota) e o **nosso** mu:

| mu | ρ=0,92 | ρ=0,56 | ρ=0,40 | ρ=0,27 | ρ=0,20 |
|---|---|---|---|---|---|
| 0,82140 | 0,000 | 0,002 | 0,040 | ~0,09 | 0,255 |
| 0,82350 | 0,000 | 0,026 | 0,217 | ~0,50 | 0,673 |
| 0,82604 | 0,000 | 0,288 | 0,798 | ~0,95 | 0,991 |

**Orçamento de mu:** com ρ=0,20, `mu=0,818 → P=0,026` e `mu=0,8235 → P=0,658`.
Ou seja, dá para **pagar ~25 linhas de mu** por descorrelação (taxa medida
1 linha de mu ↔ 3,38 linhas de sd).

## Verificação empírica (não assume normalidade)

> **RETIFICAÇÃO 2026-12-19: este bootstrap é TAUTOLÓGICO e não pode ser lido
> como teto.** Reamostrar 47 candidatos **que já existem** converge, por
> construção, para `max(deles) = 0,82998`, e `P(≥ corte) → 0` para qualquer N
> (medido até N=100 000). Isso não diz nada sobre um candidato **novo** — só
> sobre reescolher os mesmos 47. O número correto é o **P de um candidato
> específico**, não de um resample:
> ```
> sigma_teste (n=4277) = 0.00580
> melhor membro do pool, OOF 0.82998, COM gap -0.0067 -> P = 0.0040
> nosso artefato, OOF 0.831128, COM gap -0.0067      -> P = 0.0070
> nosso LB real 0.82604                              -> P = 0.0147
> ```
> **Leitura honesta: um candidato como os que temos tem ~0,4–1,5% de chance
> de bater o corte numa submissão.** O caminho não é acumular clones nem
> resamplear: é produzir um modelo com mu maior ou ρ ~0,56 com mu ≥ 0,826
> (o MLP já tem ρ=0,56, mas custa 3,5 pp de mu — a troca medida na lição 397).

## Onde o ρ cai de fato (medido)

| visão de features | nfeat | OOF | Δ mu | ρ vs artefato |
|---|---|---|---|---|
| V_espacial | 16 | 0,747153 | −0,084 | 0,521 |
| G_grupo | 19 | 0,747153 | −0,084 | 0,491 |
| S_gasto | 16 | 0,814333 | −0,017 | 0,693 |
| ALL42 | 42 | 0,813988 | −0,017 | 0,724 |

ρ entre V_espacial e S_gasto = **0,438** — o par mais descorrelacionado já
produzido. Mas o custo em mu (1,7–8,4 pp) é 3 a 14× o orçamento de 0,6 pp.

**Portanto a especificação do candidato que falta ficou mais estreita:** uma
visão de features (ou família) com ρ ≤ 0,27 contra o artefato **e** mu ≥ 0,821.
Nenhuma das 4 visões medidas satisfaz as duas condições ao mesmo tempo.

## A aritmética

```
score = acertos / 4277        (grade exata; resíduo do LB < 1e-5)
corte 0.83867  = 3587/4277    (690 erros permitidos)
nosso LB 0.82604 = 3533/4277  (744 erros)
faltam                        54 linhas líquidas
nosso OOF 0.831128             (722 erros no OOF)
```

O gap OOF→LB medido é **0,00509 = 0,89 SE** (SE binomial = 0,00573). É ruído de
amostragem: KS entre a distribuição de p no OOF e no teste dá `p = 0,148`.
Não há ganho a extrair de "corrigir o gap".

Para o LB = corte:

| cenário | OOF necessário |
|---|---|
| gap zero | 0,83867 |
| gap de 1 SE para baixo | 0,84440 |

Nosso OOF é 0,831128. **Faltam 0,0075 a 0,0133 de OOF (32 a 57 linhas).**

## Por que spread não resolve

A fronteira alcançável foi medida randomizando só as linhas ambíguas
(`|p−0,5| < t`) e preservando as confiantes:

| t | n randomizadas | mu | sigma | E[max] N=10 | N=20 | N=40 | N=80 |
|---|---|---|---|---|---|---|---|
| 0,00 | 0 | 0,83113 | 0,00000 | 0,8311 | 0,8311 | 0,8311 | 0,8311 |
| 0,05 | 762 | 0,82959 | 0,00151 | 0,8319 | 0,8324 | 0,8328 | **0,8332** |
| 0,10 | 1351 | 0,82475 | 0,00223 | 0,8282 | 0,8289 | 0,8296 | 0,8302 |
| 0,15 | 1916 | 0,81961 | 0,00249 | 0,8234 | 0,8243 | 0,8250 | 0,8256 |
| 0,20 | 2363 | 0,81443 | 0,00307 | 0,8191 | 0,8202 | 0,8211 | 0,8219 |
| 0,30 | 3134 | 0,80429 | 0,00248 | 0,8081 | 0,8089 | 0,8097 | 0,8103 |

**O melhor ponto de toda a fronteira é 0,83325 (t=0,05, N=80) — 0,0054 abaixo do
corte.** E a direção importa: randomizar sobe sigma e **derruba** mu. O produto
`mu + sigma·E[Z_N]` mal se move. **Spread não substitui mu.**

## Por que lotes não resolvem

47 candidatos reais (13 membros × 5 seeds), simulação honesta metade A escolhe /
metade B mede, 200 repetições:

| k | E[acc em B] | P(≥ 0,83867) |
|---|---|---|
| 1 | 0,82716 | 0,000 |
| 10 | 0,83034 | 0,015 |
| 40 | 0,83246 | 0,025 |
| 65 | 0,83225 | 0,035 |

Os candidatos são clones: discordância par a par **0,0545** contra **0,29** se
fossem independentes. Correlação média entre os erros: **0,813**. O máximo de N
clones converge para o mesmo limite.

## O que o top-10 implica

Com `E[Z_N]` (máximo esperado de N normais) e o LB de cada time:

| time | LB | N | mu implicado (σ=0,0058) | mu implicado (σ=0,00246) |
|---|---|---|---|---|
| DorothyTODa | 0,83867 | 40 | 0,82615 | 0,83336 |
| Small Bytes | 0,83984 | 125 | 0,82485 | 0,83348 |
| putibenwushu | 0,83680 | 20 | 0,82598 | 0,83221 |
| 刘子樱lzy | 0,83937 | 165 | 0,82383 | 0,83277 |
| halfbearhalfshark | 0,84054 | 63 | 0,82699 | 0,83479 |

Com σ binomial (candidatos independentes), mu ≈ 0,824–0,827 = **a nossa faixa**.
Com σ de clones, mu teria de ser 0,832–0,835 — **acima de tudo que já produzimos**.

Ou seja: ou os líderes têm candidatos **genuinamente independentes**, ou têm
**modelo melhor**. As duas coisas são caras, e nenhuma das duas foi produzida.

## O spec do candidato que falta

Um candidato que:
1. tenha **OOF ≥ 0,83867** (32 linhas acima do artefato), ou
2. seja parte de um conjunto com **discordância ≥ 0,15** entre si (metade do
   valor independente) **e** mu médio ≥ 0,831.

Nenhum dos 19 eixos medidos em 2026-12-18 produziu (1) ou (2).

## O que resta fora do escopo medido

- **Modelo genuinamente melhor:** 60+ eixos de feature/modelo medidos, nenhum
  com delta > 0 em 3+ seeds. As três famílias TFM abertas (TabPFN FT, TabICL,
  Mitra) fecharam negativas.
- **Gabarito/memorização:** a cauda 0,86–0,96 com N=1–4 (CADang 0,96539 = 148
  erros contra ~720 de um modelo honesto), vedada pela Section 10.

Não afirmo que 0,83867 é inalcançável. Afirmo que as vias medidas fecharam e
nomeio a via não medida que viola a regra.

## Atualização 2026-12-19 (lições 426–433)

Novos números medidos depois da retificação de 416:

### O gap OOF→LB agora tem MECANISMO (não é só "ruído amostral")

47 pares (oof, test) dos membros do bundle, mesma seed:
```
discordância par a par:  OOF 0.0448   TEST 0.0354   razão 0.791
  seed 42: 0.0498 → 0.0413 | seed 7: 0.0418 → 0.0313 | seed 99: 0.0431 → 0.0341
confiança |p−0.5|:       OOF 0.3269   TEST 0.3236   razão 0.990
```
Confiança marginal igual, **mas o teste é mais consenso** (OOF = 1 modelo/fold;
teste = média de 5 na mesma amostra). Blend precisa de discordância — por isso
todo stack que ganha OOF perde no LB (lições 261, 420, 424). O gap de ~0,008
é esse efeito, não um viés a "corrigir".

### O pool NÃO recupera o erro do artefato

```
P(certo | artefato erra): 13 membros × 5 seeds = 0.091 .. 0.189 (máx cat_base)
86 candidatos em disco:   MÁX = 0.2691  |  p1 > 0.50: 0 de 86
ganho líquido do blend:   negativo para todos
```
O oráculo 0,9313 é miragem de seleção (416): a taxa condicional que pagaria é
~0,17. Nenhum membro passado/presente paga.

### Eixos novos fechados por medição

| eixo | medição | veredito |
|---|---|---|
| FT-42 features (kernel GPU, 30 fits) | A17 0,82693 vs B42 0,81905; A17 perde do artefato (Δ −0,0045) | fechado (426) |
| Ordem global (train+test por PassengerId) | kNN ~0,50; posição como feature Δ −0,0006 p=0,58 | fechado (427) |
| Count-matching por segmento | global = threshold 0,465 (2 linhas); segmentar: −0,002 a −0,016 | fechado (428) |
| Regras puras contra o artefato (1.330 combos) | 1 linha (`Age<18 & Side=S & DeckBC`) | fechado (429) |
| Blend para recuperar erro (86 candidatos) | P(certo\|art erra) máx 0,269 | fechado (430) |
| Stack com OOF já suavizado (seed-avg) | Δ +0,0017, p=0,43; autor LB 0,82253 na direção | não passa gate (432) |
| Flip gated por "hard" (AUC 0,80) | Δ −0,0278 a −0,0003, sempre negativo | fechado (433) |

### O que fica no escopo

- Um **modelo novo** com `mu ≥ 0,833` (vídeo acima do artefato) **e/ou**
  discordância ≥ 0,15 contra o pool. O único número honesto para "um candidato
  como os que temos": P(LB ≥ corte) = 0,0070 (artefato) a 0,0147 (LB real).
- As vias fora do escopo (gabarito, LB probing) continuam vedadas (Section 10)
  e nomeadas — não são "inalcançáveis", são violação de regra.

## Atualização 2026-12-19 (lições 441–448) — o eixo "combinar as melhores submissões"

O pedido desta rodada foi: comparar as melhores submissões, achar os pontos em
comum, e derivar uma solução melhor. Foi feito, com números.

### O painel de 42 submissões com LB conhecido

Inventário completo em `/tmp/preds_matrix.npz` (42×4277) e a tabela 2×2 exata
de cada par em `/tmp/pair_decomp.csv`. Todas as 41 contas contra o artefato
fecharam em inteiros ≥0 — **a decomposição se autovalida**.

Pontos em comum medidos:

```
linhas em que TODAS as 42 concordam:   2949 (69,0%)  <- artefato concorda em 100%
linhas em que alguém discorda:         1328 (31,0%)
pares com discordância <= 100:          119 de 861
pares com discordância <= 400:          619 de 861
maior discordância observada:           643 (JB:76689 vs artefato)
```

### Correlação de erro no TESTE REAL (medida, não estimada)

```
phi de erro (861 pares): media 0.7631 | mediana 0.7397 | min 0.5109 | sd 0.1144
sqrt(1-phi) = 0.487  <- sd_entre/sd_binomial no teste
```

**Isso é o número que faltava.** A lição 431 tinha a razão de discordância
(0,791); agora está medido direto no gabarito. Consequências:

1. Erro compartilhado é a regra, não a exceção — 76% do erro é comum.
2. Qualquer estimador sem rótulo que assuma independência devolve >1. Testado:
   devolveu 1,19–1,24 para juízes de 0,82 (viés +0,38). **Não identificável.**
3. O `max-de-N` com o NOSSO spread precisa de **N ≈ 136.000** submissões para
   chegar a 0,83867 (com σ binomial precisaria de 40). O top-10 não é
   alcançável pela nossa via de seleção.

### Candidatos derivados do painel — todos indeterminados ou reprovados

```
candidato                     dif_art  acc_min  acc_max   veredito
C1_maioria42                       70  0.80851  0.83493  indeterminado
C2_maioria_pond_LB                 63  0.81131  0.83516  indeterminado
C3_maioria_div                    326  0.77344  0.84195  indeterminado
C4b_art+troca_div_unanim           32  0.81847  0.83353  indeterminado
C5_segue_melhor_discordante      1328  0.61048  0.92705  indeterminado
```

Nenhum tem `acc_min > 0,82604`. E o teste COM rótulo (OOF) reprova a mesma
regra: melhor delta +5 linhas (gate = 17).

### Por que falha — medido

```
P(juiz certo | artefato erra), OOF, 7 membros: 0.0477 .. 0.1737 (media 0.1205)
no TESTE, JB:76689 chega a 0.262 — mas phi=0.76: quem discorda também erra junto
```

### O headroom existe, a extração não

```
oráculo OOF dos 47 preditores: acc 0.91717 (720 erros)  -> BATE o corte top-10
irredutível (todos erram):      720 linhas
erro do artefato:              1468 | 718 dentro do irredutível | 750 fora
```

Os 750 são o alvo recuperável. Os métodos testados recuperam pouco:

| método | delta OOF | gate 17 |
|---|---|---|
| residual boosting (base_margin=logit(art)) | +2 | não |
| stacker LR sobre 47 probs | +5 | não |
| stacker LGB sobre 47 probs + features | +1 | não |
| regra C4b (diversos unânimes contra o artefato) | +5 | não |
| modelo de erro (AUC 0,8226) + flip | +6 | não |
| melhor flip monotônico em P(erro) | +14 (in-sample) | não |
| gêmeas "sem spend" em folds_s42 | +31 | **ruído de folda** |

O último é o mais instrutivo: +31 em `folds_s42`, mas em 10 partições
group-disjoint genuínas dá `+9 +1 +32 +8 +2 +30 +9 +2 +19 -3` (média +10,9
± 11,6, p<0,05 em 0/10). **`folds_s42` era o extremo superior.**

### Correção importante: o "piso de erro de 4%" não existe

A lição 65 (e o briefing) diziam "4,08% de erro" e foram lidos como acc 0,959.
O relatório de origem registra `0.80939` em n=3800 — a taxa é **condicional a
predições confiantes**, não marginal. Reprodução direta (metade dos grupos,
5 seeds): **0,80343**. Confirma a lição #2 (0,80–0,82), não um teto de 0,96.

### O que fica no escopo

- Um **modelo novo** com `mu ≥ 0,833` e/ou discordância ≥ 0,15 contra o pool.
- **Um pool de membros genuinamente independentes** (phi << 0,76). O pool atual
  tem phi = 0,76; é isso — não a falta de modelos — que impede a extração.
  Com phi = 0,76, chegar ao corte exige N ≈ 136.000 candidatos; com phi = 0,
  bastam 40. **O gargalo é a independência, e ela não foi produzida por
  nenhum dos 60+ eixos medidos.**
- As vias fora do escopo (gabarito, LB probing) continuam vedadas (Section 10)
  e nomeadas — não são "inalcançáveis", são violação de regra.

## Atualização 2026-12-19 (lições 449–456) — o stacker de 19 e a prova da não-transferência

O único candidato da história do projeto com delta OOF acima do gate 366
(+17 linhas) em **10/10 partições** foi testado até o fim — e reprovado pela
prova aritmética e pela prova sem rótulo.

### O pool de 19 e o resultado principal

```
preditores: artefato + 13 membros TabPFN (média 5 seeds) + 6 famílias diversas
  diversas: my_nn ρ=0,56 | resmlp 0,60 | nn_emb 0,617 | et_deep 0,631 | svm_rbf 0,639 | xgb_dart 0,700
método: z-score do logit por coluna, LR (α=0,3), 10 partições group-disjoint
```

| escala | delta | ≥17 | p<0,05 | precisão |
|---|---|---|---|---|
| S (média 5 seeds, como o teste) | **+30,4 ± 8,0** | **10/10** | 2/10 | 0,548 |
| E (OOF 1 modelo/fold) | −0,2 ± 5,5 | 0/10 | 0/10 | — |
| E→S (pipeline real) | **+8,6 ± 4,7** | 1/10 | 0/10 | 0,510 |

**O ganho não transfere de escala.** O pipeline real treina em E (OOF) e aplica
em S (teste); lá o delta é +8,6 com p<0,05 em 0/10.

### A prova aritmética: o ganho vive onde o artefato é incerto

```
|art−.5|        n    art_err  ganho  perda  delta   prec
[0.00,0.05)   762     365      132    116    +16    .532
[0.05,0.10)   589     248       27     31     −4
[0.10,0.20)  1012     376       16      8     +8    .667
[0.20,0.50)  6330     479        1      1     +0
```

92% dos flips do stacker estão em `|art−.5|<0,10`. No **teste** há 4× menos
flips (109 contra ~300 no OOF) porque o `test_prob` é consenso de 5 modelos
(corr logit artefato×membro 0,9987 vs 0,9904 no OOF). Precisão casada por
estrato nos 106 flips do teste: **0,517 → +3,6 linhas → LB ≈ 0,8269,
IC95 [−17, +24]**.

### A prova sem rótulo: teto 0,8324, abaixo do corte

```
factível: [0.81420, 0.83220]  = erros [718, 795]
limite superior trivial: 0.83236 (3560 acertos), pelo stack7 (LB 0.82207, d=44)
corte top-10 = 0.83867 (690 erros) | artefato = 0.82604
```

**O candidato não alcança o top-10 nem no seu extremo otimista.**

### Controles que fecham o mecanismo

| controle | delta |
|---|---|
| LR só artefato + 6 diversas (sem clones) | +0,0 a −2,7 |
| blend artefato + média das diversas | −6,5 |
| NNLS sobre logits (pesos ≥0) | −70,0 |
| LR 19 completo (com clones) | +16,2 |
| regra direta k diversas + confiante (16 combos) | −36 a −245 |
| votação entre seeds 5/5 (7 membros) | −73 a +8 |
| pool de 50 / 140 preditores | +16,0 / −19,5 |
| transferência entre seeds (diagonal vs fora) | +20,0 vs +13,7 |

**Sem pesos negativos entre clones o ganho é nulo; com eles o efeito é real
no OOF (transfere entre seeds) mas o teste é outra escala e o efeito
desaparece.**

### O que fica no escopo

- Um **modelo novo** com `mu ≥ 0,833` **e/ou** discordância ≥ 0,15 contra o pool.
- **Um pool com phi << 0,76** (independência de erro) — o pool atual tem
  phi = 0,76; nenhum dos 140 preditores disponíveis quebra ρ = 0,55.
- **A via de features**: o erro é previsível (AUC 0,82) mas a decisão de flip
  não chega a +17 em nenhum método testado (≤ +14 in-sample).
- As vias fora do escopo (gabarito, LB probing) continuam vedadas (Section 10)
  e nomeadas — não são "inalcançáveis", são violação de regra.
