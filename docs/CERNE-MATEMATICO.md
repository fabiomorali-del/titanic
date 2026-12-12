# O cerne matematico do Spaceship Titanic

Documento para consulta externa. Todo numero abaixo foi MEDIDO neste repositorio,
com caminho e script indicados. Nenhum e estimativa nem numero de forum.

Data: 2026-12-11. Dados: `data/shared/train.csv` (8.693 linhas, sha256
`17336d55...`), `test.csv` (4.277 linhas, sha256 `3c02b070...`).

---

## 1. O problema, na forma matematica

Classificacao binaria com metrica de acuracia. Seja `y_i in {0,1}` a etiqueta
`Transported`, `x_i` o vetor de features da linha `i`, e `f: x -> [0,1]` o
classificador. A decisao e `yhat_i = 1[f(x_i) > tau]` e o objetivo e

    maximizar  Acc = (1/n) * sum_i 1[yhat_i = y_i]

com `tau = 0.5` por padrao (otimizar `tau` e um eixo separado, ainda nao medido).

Escrevendo `E = 1 - Acc` (taxa de erro), a competicao se reduz a uma pergunta
unica:

> qual e o menor `E` alcancavel dado `x`, e o que em `x` ainda nao foi usado?

O `E` medido hoje e **0.1850** (out-of-fold, CatBoost, 5 folds, seed 42) e
**0.18459** na media de 3 seeds x 5 folds (CV 0.81541 +/- 0.00649).

---

## 2. A moeda certa: entropia, nao acuracia

Acuracia engana a intuicao sobre o tamanho do salto. Com taxa base `p = 0.50362`
(4378 True, 4315 False em 8.693), o alvo tem

    H(y) = H2(0.50362) = 0.99996 bit por exemplo

ou seja, o alvo e uma moeda quase perfeitamente justa: nao ha classe majoritaria
para explorar.

**Cuidado com uma igualdade que parece certa e nao e** (corrigido apos parecer
externo). Seja `Z = 1[y != yhat]` o indicador de erro. Como `y` e recuperavel de
`(Z, yhat)`, vale

    H(y | yhat) = H(Z | yhat)  <=  H(Z) = H2(E)

A **igualdade** `H(y|yhat) = H2(E)` so vale quando o erro e independente da
classe prevista. Ou seja: `H2(E)` e uma **cota superior**, nao o valor. Portanto
`1 - H2(E)` **nao e** a informacao mutua `I(y;yhat)`; e so uma variacao do
indicador de erro.

O valor correto, medido pela matriz de confusao out-of-fold (media de 3 seeds):

    H(y)      = 0.99996
    H(y|yhat) = 0.68240
    I(y;yhat) = 0.31756 bits     (o que o modelo extrai hoje)
    H2(E)     = 0.68240          (coincide aqui, mas por simetria do erro)

A coincidencia e um caso particular (falsos positivos 0.0921 ~ falsos negativos
0.0889), nao uma lei. Registre `I(y;yhat)` como o numero honesto.

A conta de linhas continua valida e e a que importa para o leaderboard:

    13 pontos de acuracia em 4277 linhas = 0.013 * 4277 = 55.6 linhas
    de 0.815 para 0.830 = 0.015 * 4277 = 64.2 linhas

**A conta que importa:** sair de 0.815 para 0.83 de acuracia e corrigir **~64
linhas** de test (de 4277). Por isso qualquer proposta tem de vir com o numero de
linhas que corrige e quantas estraga, nao com "melhorou".

---

## 3. O teto: o que a curva de colisao realmente mede (e nao mede)

Este e o ponto metodologico central, e aqui o primeiro texto deste documento
**estava errado**. Corrigido apos dois pareceres externos independentes.

Script: `src/bayes_floor.py`. Saida: `reports/bayes_floor.json`.

A receita e agrupar linhas por features progressivamente mais finas e medir
quanto discordam da maioria do proprio grupo.

| granularidade | features da chave | grupos | colisoes | linhas colidentes | desacordo |
|---|---|---|---|---|---|
| grossa | Age//20, CNum//500, gasto em bins | 2004 | 966 | 7655 | **0.2204** |
| media  | Age//10, CNum//200 | 4081 | 1573 | 6185 | **0.1842** |
| fina   | Age//5, CNum//50 | 7434 | 911 | 2170 | **0.1309** |
| bruta  | Age, gastos, CNum exatos | 8675 | 17 | 35 | **0.0857** |

### Erro 1: o denominador

A coluna `desacordo` e **condicional as linhas colidentes**, nao uma taxa sobre o
dataset. No nivel bruto: 3 linhas de desacordo em **35** linhas colidentes =
0.0857. Como fracao do dataset inteiro seria `3/8693 = 0.00035`. Comparar 0.0857
com o erro OOF de 0.185 **e a comparacao errada**: sao denominadores diferentes.
O parecer externo esta certo nisso.

### Erro 2: a estimativa do nivel bruto nao tem precisao

Com 17 grupos e 35 linhas, o intervalo de Wilson 95% para 0.0857 e
**[0.030, 0.224]** — e ele **contem 0.181** (o erro do modelo). O nivel fino
(284/2170) da **[0.117, 0.146]**. Portanto:

> **a curva de colisao nao distingue "modelo no teto" de "modelo com folga".**
> Ela e um diagnostico exploratorio, nao uma estimativa de piso de Bayes.

A frase anterior deste documento ("folga de 5 a 8 pontos") **nao esta sustentada**
e foi retirada. O que se pode afirmar, com o dado na mao:

- o desacordo cai monotonicamente quando as features afinam (0.220 -> 0.086);
- a maior parte dessa queda e artefato do agrupamento grosso, que junta linhas
  que nao sao identicas (911 colisoes no fino contra 17 no bruto: ~894 delas
  sao espurias);
- **nao sabemos, com estes dados, quanto erro e ruido de rotulo e quanto e
  underfit do modelo.**

Se a estimativa de piso for necessaria, ela exige outro metodo (ex.: aprendizado
com rotulos ruidosos, ou o teste de ruido de Northcutt et al.), nao colisao
empirica in-sample.

### Erro 3: a curva de capacity nao responde a mesma pergunta

`src/capacity_curve.py` mostra CV com pico em depth 6 (0.81541) e queda depois
(0.81061 em depth 10) enquanto o treino sobe a 0.96480. Isso caracteriza
**overfit de capacidade**, e nao underfit. Combina com o fato de 23 grupos de
features terem dado nulo: nao falta capacidade, e nao foi achado sinal novo.
Mas nao quantifica o teto.

---

## 4. O que ja foi excluido por medicao (nao por opiniao)

Tudo abaixo foi testado com **CatBoost, 3 seeds (42, 7, 2024) x 5 folds, teste t
de Student pareado por dobra** (`src/cv.py::paired_test`), com IC95 do delta.
Delta cujo intervalo contem zero nao e ganho.

Bateria base, o piso a bater:

    CatBoost  base  0.81541 +/- 0.00649   (15 dobras)
    LightGBM        0.81107 (+/- 0.00433 vs base, p=0.0084)
    XGBoost         0.80916 (-0.00625 vs base, p=0.0006)

Features testadas e **rejeitadas** (23 grupos, todos com IC95 contendo zero):

| grupo | o que e | CV | delta | p |
|---|---|---|---|---|
| SECTOR | (Deck, CNum//100) categorico | 0.81506 | -0.00035 | 0.802 |
| SECTOR_200 | (Deck, CNum//200) | 0.81506 | -0.00035 | 0.762 |
| DECK_PCT | posicao relativa no deck | 0.81583 | +0.00042 | 0.735 |
| ANOM_BAND | flag Deck G, 800<=CNum<=1200 | 0.81426 | -0.00115 | 0.337 |
| GRP_SPEND_SHARE | gasto pessoal / gasto do grupo | 0.81518 | -0.00023 | 0.850 |
| GRP_AGE | Age - mediana do grupo | 0.81548 | +0.00008 | 0.930 |
| CABIN_OCC | ocupacao da cabine | 0.81525 | -0.00015 | 0.882 |
| SPEND_SPLIT | luxo vs social | 0.81430 | +0.00138 | 0.315 |
| NO_SPEND | gasto total zero | 0.81318 | +0.00027 | 0.334 |
| CABIN_REGION | bloco de 300 | 0.81230 | -0.00061 | 0.522 |
| GROUP_SIZE | tamanho do grupo | 0.81226 | -0.00065 | 0.566 |
| SOLO | viaja sozinho | 0.81295 | +0.00004 | 0.961 |
| IMPUTE_GROUP | imputacao por grupo | 0.81173 | -0.00119 | 0.307 |
| DECK_SAFE | deck de taxa alta | 0.81269 | -0.00023 | 0.884 |
| SURNAME | tamanho de familia por sobrenome | 0.81284 | -0.00008 | 0.935 |
| MISSING_FLAGS | flags de ausencia | 0.81364 | +0.00073 | 0.413 |

Ablation de remocao (leave-one-out, LightGBM, base 0.81292): remover `log1p` dos
gastos custa **-5.65 pontos** (0.75643, p=0.0000); remover `CabNum` custa
**-0.85 ponto** (0.80440, p=0.0003); remover `CABIN_COUNT` e `TOTAL` empatam.
Portanto: `log1p` e `CabNum` **sao** sinal, e o resto da base nao tem peca
removivel.

Outras rotas fechadas por medicao:

- **Imputacao logica deterministica** (`src/impute.py`): 14 regras, premissas
  reconferidas contra o dado bruto com **0 violacoes**, 1046 de 3441 celulas
  NaN recuperadas. Efeito no CV: **zero**, dentro do ruido. Medido, nao suposto.
- **Capacidade do modelo** (`src/capacity_curve.py`): CV por profundidade
  depth 3 -> 0.80559, 4 -> 0.81138, **6 -> 0.81541 (pico)**, 8 -> 0.81357,
  10 -> 0.81061. Treino sobe ate 0.96480. E overfit de capacidade, nao
  underfit: mais capacidade piora.
- **Vizinhanca** (1-NN/3-NN/5-NN com distancia de Hamming): 0.659 / 0.689 /
  0.707. Nao ha estrutura de vizinhanca local.
- **Classificador quantico variacional** (PennyLane, 9 qubits, 25 epocas):
  0.616 contra 0.756 da regressao logistica nas mesmas features e dobras.
- **Genero derivado do nome, tamanho de familia por sobrenome**: ganho zero a
  negativo (nomes sao sinteticos; 219 duplicatas exatas nao sao a mesma pessoa).
- **Criar so o total de gasto e apagar as 5 colunas**: -4.7 pontos.
- **StratifiedGroupKFold por GroupId** contra StratifiedKFold: 0.81721 vs
  0.80962 numa seed, dentro de 1 desvio de 5 dobras. Nao ha vazamento por
  grupo (os 6217 grupos do train e 3063 do test tem **intersecao zero**).

---

## 5. A estrutura que sobrou: o bolsao do Deck G

Depois de excluir tudo, sobrou **uma** estrutura estatistica grande e nao
explicada por nenhuma feature testada. Ela e tridimensional:

**Deck G x faixa de numero de cabine x Side.**

Taxa de `Transported` medida no train:

| regiao | taxa | n |
|---|---|---|
| Deck G, CNum 800-1200, Side **S** | **0.8743** | 342 |
| Deck G, CNum 800-1200, Side P | 0.4960 | 347 |
| Deck G, fora da faixa, Side S | 0.4780 | 941 |
| Deck G, fora da faixa, Side P | 0.4310 | 929 |

Intervalo de Wilson 95% para 0.8743 com n=342: **[0.835, 0.906]**.

O teste que prova que **nao e composicao**: controlando `CryoSleep=False` **e**
`gasto>0` (o nucleo dificil, onde o modelo mais erra), o Deck G tem taxa 0.291 —
identica a E (0.281), F (0.275), D (0.277), A (0.285). Ou seja, **fora** da faixa
800-1200 o Deck G nao tem nada de especial. **Dentro** da faixa, o mesmo nucleo
dificil salta para 0.538 (800-1000) e 0.443 (1000-1200). Grupos e ocupacao de
cabine sao iguais dentro e fora da faixa (media 1.30 vs 1.28 passageiros por
grupo; ocupacao 1.87 vs 1.84), entao nao ha confundidor de agregacao.

E ha um padrao sistemico menor junto: **Side S supera Side P em todos os decks**
(A 0.547/0.436, B 0.784/0.674, C 0.764/0.581, D 0.465/0.403, E 0.371/0.343,
F 0.471/0.411, G 0.584/0.448).

### O contra-argumento, medido

"Entao basta forcar essa celula para 1." **Nao.** Medido no out-of-fold:

```
celula G/800-1200/S, n=342, taxa real 0.8743, predicao media 0.8105
matriz de confusao:  TP=288  FN=11  FP=11  TN=32
acuracia atual na celula: 320/342 = 0.9357
forcar a celula inteira para 1: 299/342 = 0.8743   (delta = -6.14 pontos)
```

**Correcao de uma explicacao errada do texto anterior.** Eu escrevi que forcar
"cria 11 falsos positivos". Nao e isso: os 11 FP existentes continuam, os **11
FN viram TP**, e os **32 TN viram FP**. O resultado e `TP=299, FN=0, FP=43,
TN=0`. Os acertos caem de 320 para 299, ou seja **perdem-se 21 acertos = 32 TN
ganhos menos 11 FN recuperados**. A queda de 6.14 pontos estava certa; a
contabilidade estava errada. O parecer externo pegou isso.

A consequencia permanece e e o ponto central: o modelo **ja acerta 93.6%** da
celula; os 11 falsos negativos tem probabilidade entre 0.301 e 0.492, colados na
fronteira. **A celula nao e erro grosseiro: e caso de fronteira.** Qualquer
pos-processamento tem de ser aplicado **so** na faixa de probabilidade
[0.30, 0.50] dentro da celula, e isso precisa de medicao, nao de regra.

Isso e o exemplo concreto da armadilha central desta competicao: a estrutura
bruta existe (0.874 contra 0.496), mas o modelo calibrado ja a consome quase
toda. O ganho nao esta em "ver" a estrutura, e sim nos casos de fronteira.

### O teste que ja foi feito nesta hipotese, e deu null

`src/exp_cell3.py` (saida `reports/exp_cell3.json`) testou a interacao completa
de 3 vias em duas versoes, com o mesmo protocolo pareado:

| versao | o que faz | CV | delta | IC95 | p |
|---|---|---|---|---|---|
| base | CatBoost atual | 0.81541 | - | - | - |
| Cell3 direta | binaria (Deck=G)&(800<=CNum<=1200)&(Side=S), definida no train inteiro | 0.81349 | **-0.00192** | [-0.00408, +0.00025] | 0.078 |
| Lift aninhado | mapa de celulas (Deck,faixa,Side) redescoberto **dentro de cada dobra de treino** | 0.81372 | **-0.00169** | [-0.00452, +0.00115] | 0.223 |

As 15 dobras encontraram de 4 a 6 celulas com lift alto e n>=100. **Nenhuma
versao ganhou; as duas perderam.** A versao "aninhada" e a honesta: nenhuma
celula e definida com dado de validacao. Se houvesse sinal generalizavel na
interacao de 3 vias, ela teria aparecido ali.

Registro honesto do que isso significa: **com o protocolo deste repositorio, a
hipotese da celula G/800-1200/S nao se confirmou como ganho de CV.** O que
continua verdadeiro e o fato descritivo (a taxa real difere entre os lados), mas
o GBDT calibrado ja o absorve. Os pareceres externos que projetaram +0.54pp ou
+3.2pp a favor de forcar a celula fizeram a conta **sem** descontar o
desempenho atual dentro da celula, e ambos erraram o sinal.

---

## 6. O resumo em cinco linhas (versao corrigida)

1. Acuracia com alvo 50/50: `H(y) = 0.99996` bit. Sair de 0.815 para 0.830 =
   **~64 linhas** de test. Cuidado: `H2(E)` e cota superior de `H(y|yhat)`, nao
   igualdade; a informacao mutua medida e `I(y;yhat) = 0.3176` bits.
2. **Nao sabemos estimar o teto com os dados deste repositorio.** A curva de
   colisao tem denominador condicional (3/35 no nivel bruto), e com 35 linhas o
   IC95 vai de 0.030 a 0.224 — largo o bastante para conter o erro do modelo
   (0.181). Ela e diagnostico exploratorio, nao piso de Bayes. A afirmacao
   anterior de "folga de 5-8 pontos" **foi retirada por falta de suporte**.
3. Capacidade nao e o gargalo: CV tem pico em depth 6 e cai depois, treino sobe
   a 0.965. E overfit de capacidade. E **24 grupos de features** passaram pelo
   teste pareado sem ganho significativo.
4. A unica estrutura descritiva grande e **Deck G x CNum 800-1200 x Side S**
   (0.874 contra 0.496 do lado oposto, n=342, Wilson95 [0.835, 0.906]). Testada
   como feature (direta e aninhada): **as duas perderam** (-0.0019 e -0.0017).
5. O modelo **ja acerta 93.6%** dessa celula; os 11 falsos negativos tem
   probabilidade 0.301-0.492, colados na fronteira. Forcar a celula para 1 custa
   -6.14 pontos. **O ganho nao esta em ver a estrutura, e sim na fronteira.**

### O que sobra como caminho honesto

Nao ha, hoje, nenhum candidato medido com ganho de CV. As rotas ainda nao
testadas e que a literatura apoia sao todas de **fronteira e diversidade**, nao
de feature:

- **limiar `tau`**: no OOF, `tau=0.510` da 0.82020 contra 0.81893 em `tau=0.5`
  (+0.00127). E baratissimo, mas exige escolher `tau` **dentro** do treino de
  cada dobra, senao e otimizacao no proprio OOF.
- **diversidade de modelo** (MLP tabular, TabPFN): as arvores correlacionam
  muito; um modelo que erra diferente e o unico jeito de mover a fronteira.
- **calibracao** (isotonic/Platt por segmento): melhora log-loss; ganho de
  acuracia so se mover casos atraves de `tau`, e isso tem de ser medido por
  dobra.

Nenhuma dessas foi medida ainda. Qualquer uma delas tem de passar pelo mesmo
`paired_test` de 3 seeds x 5 folds, com o numero de linhas que corrige e que
estraga.

---

## 7. Ferramentas deste repositorio

| caminho | funcao |
|---|---|
| `src/features.py` | monta features por GRUPO nomeado, train e test na mesma passada |
| `src/cv.py` | StratifiedKFold, reproducao do baseline, teste t pareado com IC95 |
| `src/ablation.py` | ablation forward + leave-one-out, salva `reports/ablation.csv` |
| `src/impute.py` | 14 regras logicas deterministicas, com verificacao de premissa |
| `src/bayes_floor.py` | curva de colisao: estima o teto de ruido de rotulo |
| `src/capacity_curve.py` | CV por profundidade: overfit vs underfit |
| `src/exp_spatial.py` | testa os grupos espaciais com o teste pareado |
| `src/exp_group_rel.py` | testa features relativas ao grupo |
| `src/train.py` | LightGBM/CatBoost/XGBoost nas mesmas dobras, `reports/models.csv` |
| `reports/ablation.csv` | 15 linhas de ablation (forward + leave-one-out) |
| `reports/bayes_floor.json` | a curva de colisao, 4 granularidades |
| `reports/capacity_curve.json` | a curva de capacidade, 5 profundidades |
| `docs/LICOES.md` | 19 licoes validadas, com o erro que cada uma custou |
```
