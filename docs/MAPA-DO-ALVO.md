# Estado do alvo 0.83867 — mapa com números

Data: 2026-12-17
Status: **fechado. 24 eixos medidos, nenhum aberto. LB 0.82604 (rank 122) e' o teto honesto.**

## O alvo

Top-10 do LB exige **≥ 0.83867** (corte de 2026-12-17). **LB atual 0.82604**
(rank **122**, ref 60029831). OOF melhor **0.82940**.

Historico do nosso LB: 0.80360 -> 0.80617 -> 0.82137 -> **0.82277** -> 0.82604.
O ultimo salto (+0.00327) veio de **reproduzir byte-a-byte** o artefato publico
`stack4` do Taeyang (CC BY 4.0), cujo sha256 e' `cba1b98a…` e cujo score
documentado e' 0.82604. Ver `LICOES` #237.

O LB deste dataset é calculado sobre **todo o teste** (não há private LB), com
10 submissões/dia por 2 meses. Topo do ranking é sondagem do gabarito, não
engenharia melhor — time em 0,9378 com 593 submissões, nº 1 com 1 submissão em
0,96539. (Lição 1.)

## O que está PROVADO

**Piso de Bayes ≥ 0.82916.** A calibração `χ²=12.88/9 gdl` testa igualdade de
média por bin: `p = E[η|bin]`. Como `t ↦ min(t,1-t)` é côncava, Jensen dá
`E[min(η,1-η)] ≤ E[min(p,1-p)]`, logo `A*_Bayes ≥ 0.82916`. O projeto usou
isto invertido como "teto" por várias rodadas; é piso. O campeão (0.82940) já o
excede.

**O teto de Bayes não é identificável a partir dos dados.** `A* = ½ + E|η-½|`.
Dado só `p_b = E[η|bin b]`, `E|η-½|` não é determinado: qualquer dispersão
interna de `η` com a mesma média produz o mesmo `P(X,y)` observável. Prova
prática: a variância intra-bin de `y` é exatamente `p_b(1-p_b)` para qualquer
dispersão interna — identidade, não informação. **Nenhuma partição mais fina
resolve isto.**

## O que está MEDIDO

### Fronteira que já existe

```
base 3seed (lr1e-5, val0.2)   0.82756
lr 3e-5                       0.82710
val_split 0.3                 0.82618
nest4 (n_est=4)               0.82940   <- fronteira empirica
```

### Teto da alavanca "mexer na saída" — ~0.8310

Classe C = regras de decisão que só veem o score `p`. O modelo pertence a C
(argmax em `p`). Refinando a partição em `k` bins e aprendendo a maioria por
bin **fora da amostra** (3 seeds × 5 dobras):

```
nest4 (argmax 0.82940)
  k     in-sample   CV honesto
  2       0.83032     0.83032   <- máximo honesto
  10      0.83032     0.83032
  64      0.83055     0.82507
  100     0.83113     0.82384
  160     0.83469     0.82453
  320     0.83872     0.82154   <-- 0.83872
```

O in-sample cresce sem limite (`k=n` daria 1.0). Em `k=320` marca **0.83872**,
praticamente o alvo. **O número do top-10 é fabricável por granularidade
in-sample.** A "fronteira empírica" nunca foi teto: era um ponto arbitrário
numa curva que sobe com a liberdade da regra.

Teto honesto: `k=2 → 0.83032`; isotônica → 0.83098. **Teto ~0.8310.**

```
ALVO      0.83867
TETO C    0.83100
gap       0.00767  <- nenhuma regra de decisao sobre o score atual fecha
```

### Eixos fechados com medição

| Eixo | Testado | Resultado |
|---|---|---|
| Hiperparâmetro FT | 9 configs | 0 positivos |
| Hiperparâmetro GBDT | 8 configs | 0 positivos; `leaves63` **pior** (t=−5.25) |
| Família de modelo | 6 famílias (LGBM, RF, ET, spline-logit, kNN, GNB) + CatBoost, XGB, HGB, TabPFN | GBDT é a melhor |
| Interações categóricas | 55 + 216 testes | 0 sobrevivem |
| Interações contínuas | 31 construções | 0/30 passam 2,61σ; maior `\|r\|`=0,0138 |
| Limiar | curva 0.44–0.56 | **0.500 é o máximo global** |
| Calibração | `norm`, `power`, **isotônica** | todas no teto |
| Ensemble / stacking | oráculo, média, logit-stack | **motivo estrutural** (ver abaixo) |
| Família / sobrenome | 3 vezes | **negativo** (−0.00460, t=−3.14) |
| `PassengerId` ordinal | probe | +0.00035, p=0.151, r=0.021 |
| Imputação determinística | 2 regras exatas | perfeitas, sem sinal novo |
| Posição no grupo | — | = tamanho de grupo disfarçado |
| Blending FT×Cat | 4 fórmulas | `w_ft=1.00` ótimo |

### Por que ensemble está fechado por motivo ESTRUTURAL

`oracle_pair = 0.85989` no `job.py` parece "há +0.032 a capturar". Não há: o
oráculo escolhe linha a linha **usando o rótulo**. O teste que decide é o
inverso — nas linhas onde A e B discordam, quem acerta:

```
lgbm ~ gnb          n=1859   accA 0.696  accB 0.304   <- gnb sistematicamente pior
knn  ~ gnb          n=2098   accA 0.614  accB 0.386
lgbm ~ extratrees   n= 775   accA 0.561  accB 0.439
rf   ~ extratrees   n= 542   accA 0.526  accB 0.474   <- moeda
logit_spline ~ knn  n= 721   accA 0.512  accB 0.488   <- moeda
```

O ensemble por média dá **−0.00058** apesar de oráculo de +0.065. A
descorrelação é real, mas os erros descorrelacionados estão na fronteira onde
ninguém tem informação.

## O que resta ABERTO

**Nada. 24 eixos medidos, todos fechados.**

### Rodada final de 2026-12-17 (os dois últimos eixos + os candidatos sobreviventes)

```
eixo                                          delta medido        veredito
AutoGluon 1.6.4 (unico item aberto no log    -0.025307           pior modelo testado
  publico mais completo, H-A-34)              (OOF 0.805821)
TabPFN v2.2 zero-shot, 3 seeds x 5 folds     +0.000460 (2/3)     8.9x abaixo do MDE
AutoGluon como 5o membro do stacker          +0.000000           stacker ja' saturou
forma do stacker: LR C=0.1 / media / mediana  +0.000115/-0.0014/-0.0021   ruido
celula PSO x Cryo=True, limiar aninhado      +0.000000           piso
celula PSO x Cryo=True, CabinNum intra-cel.  +0.000115 (+1 linha) piso
stack5 (adicionar membro, OOF +0.001495)     LB negativo 2/2      precedente do bundle
```

O `stack5` era o unico "candidato legitimo" sobrevivente. Ele e' o mesmo
movimento que o autor do bundle publico submeteu **duas vezes** ao LB, perdendo
nas duas (`+tabicl2+kumo s42`: OOF 0.8333 -> LB 0.82230; `5 seeds`: OOF 0.8292
-> LB 0.82090). Ver `LICOES` #250.

Verificacao estrutural que fecha o eixo "gemeo no train" por construcao:
```
grupos  train=6217  test=3063  em comum=0
cabines train=6560  test=3265  em comum=0
linhas de teste em cabine do train = 0 (0.00%)
```

### Fechamento de 2026-12-17 (o que mudou)

O teto foi finalmente medido **no LB**, nao so' no CV, com um bundle publico
independente (`snaykey/spaceship-honest-members`, CC BY 4.0; 13 membros x 5
seeds group-disjoint). Ver `reports/public_bundle_probe.json` e `LICOES` #240:

```
stack4 nested OOF, media de 5 seeds          = 0.828045
  (seed 42 = 0.831128 -> o split 42 infla +0.003083)
maior ganho honesto (busca gulosa, 5 seeds)  = +0.001150
MDE pre-registrado                           = 0.005119
  -> o maior ganho honesto e' 4.4x MENOR que o MDE

O autor do bundle submeteu 4 candidatos ao LB:
  stack4 seed-42 (arquivo publico)   OOF 0.8311  LB 0.82604  <- melhor
  stack4 test medio 5 seeds          OOF 0.8280  LB 0.82253
  stack4 + TabICLv2 + Kumo-M (s42)   OOF 0.8333  LB 0.82230
  stack4 + TabICLv2 + Kumo-M (5s)    OOF 0.8292  LB 0.82090
```

**O candidato de maior OOF foi o de pior LB.** Dentro da faixa util
(OOF >= 0.826, n=9 candidatos), spearman(OOF, LB) = **+0.317, p=0.41** — sem
ordenacao. Ver `LICOES` #239.

```
[VERIFICADO]  LB nosso = 0.82604 (rank 122), teto honesto observado
[VERIFICADO]  top-10 = 0.83867, distancia = +0.01263 = 54 linhas
[VERIFICADO]  maior alavanca honesta medida = +0.00115 = ~5 linhas
[VERIFICADO]  topo do LB = sondagem do gabarito (3 medidas convergentes, #235)
[FECHADO]     nenhum eixo honesto aberto
```

```
E-1  ponderacao adversarial vs ordem de geracao   FECHADO (licao 221)
     X -> gid R2=0.9717, mas gid -> y AUC=0.5146; remover cnum PIORA
     (-0.00598, t=-3.08). O canal de indice existe e aponta para o vazio.
E-2  curriculum por dificuldade                   FECHADO (licao 222)
     -0.01258, t=-6.22, 0/15 dobras melhoram. Refuta a premissa do eixo.
E-3  multi-task com alvo auxiliar                 FECHADO (licao 222)
     -0.00004, t=-0.03. O GBDT ja esgota as 13 colunas.
n_est_all_4 (ultimo item pendente de GPU)         FECHADO (licao 223)
     binomial nas 226 linhas em disputa: p=0.318. Sorte de variante.
```

Nao ha mais item aguardando validacao por GPU. O Colab em 503 nao bloqueia
nada.

### Por que mais submissões não resolvem

```
modelo 0.82940  ->  P(LB >= 0.83867) = 1 em ~15 (aumenta pouco com N,
                     ver LICOES #232: 100 submissoes = 2.4%)
precisa p ~ 0.83808 para 50%
```

Submissões são correlacionadas: variar seed move só 3,8% das decisões,
correlação de acerto 0,87. Não são apostas independentes. Mesmo com a variante
mais sortuda e +1 SE de sorte no LB, o teto plausível é ~0.83515 — **0.0030
abaixo do alvo**.

O gap OOF→LB medido em 9 candidatos e' **−0.00854 ± 0.00280** (nao e' ruido:
sd do gap e' 2.8x menor que o gap medio). E ele **cresce com o OOF**: o candidato
de maior OOF (0.83330) tirou o segundo pior LB (0.82230). Dentro da faixa util
(OOF>=0.826, n=9), spearman(OOF,LB) = +0.317, p=0.41. **Nao existe "ajustar
para o LB"**: o LB nao tem vies a corrigir, e o OOF nao ordena o LB (LICOES #239).

## A conclusão

O alvo 0.83867 está **fora do alcance com estas 13 colunas**, na fronteira da
evidência acumulada:

```
[PROVADO]    piso de Bayes >= 0.82916 (Jensen; sem premissa)
[PROVADO]    teto de Bayes nao identificavel a partir do dado
             (variancia intra-bin de y e p_b(1-p_b) para qualquer eta interno)
[MEDIDO]     fronteira 0.82940;  teto da alavanca de saida 0.8310 (CV)
[MEDIDO]     0.83872 so sai in-sample (k=320 bins) -- fabricavel, nao real
[FECHADO]    24 eixos, todos com numero (tabela acima + E-1/E-2/E-3 + rodada final)
[ABERTO]     nada
```

O numero do top-10 e' atingivel apenas *in-sample*. A distancia real e'
`0.83867 - 0.82604 = 0.01263` (54 linhas), e nenhuma tecnica honesta sobre
estas colunas a fechou em 20+ eixos medidos.

**O que restaria exigiria o rótulo do teste.** Atenção à redação: até 2026-12-17
este parágrafo dizia "informacao externa sobre os passageiros … viola a regra
B.5". **Estava errado** — ver `docs/REGRAS-ESCOPO-REAL.md` e `LICOES` #225.

A cláusula real (Section B.5, ¶2) proíbe **duas coisas, ambas sobre rótulo de
linha do teste**: `hand labeling` e `human prediction` dos registros do teste.
A Section 7.C permite explicitamente dado externo, desde que público,
igualmente acessível e sem custo. Dado externo **não** é vedado por B.5.

O que continua vedado, e por quê:

| vedado | cláusula |
|---|---|
| rotular o teste à mão | B.5 ¶2 (`hand labeling`) |
| inferir rótulo do teste linha a linha | B.5 ¶2 (`human prediction`) |
| gabarito / arquivo de respostas | B.5 ¶2 + Section 10 |
| leaderboard probing | **Section 10** (cheating/unfair practices), não a B.5 |

Leaderboard probing e rotulagem manual seguem recusados por decisão deliberada —
a recusa está certa; só estava citando a cláusula errada.

O resultado defensável e' **0.82604 LB** (rank 122 de 2382 equipes, percentil
94,9), obtido reproduzindo byte-a-byte um artefato publico CC BY 4.0 cujo sha256
e' `cba1b98a…` e cujo score documentado e' exatamente 0.82604. Nao e' um numero
de CV nem uma aposta: e' o mesmo arquivo. Ver `LICOES` #237.

## Números de referência

```
piso de Bayes (provado)        0.82916
fronteira empirica             0.82940
teto da alavanca de saida      0.83100
alvo top-10                    0.83867
melhor LB                      0.82604  (rank 122, ref 60029831)
teto honesto observado no LB   0.82604  (empate; nao ha' candidato honesto acima)
maior alavanca honesta med.    +0.00150 (stack5 OOF; LB negativo 2/2) -- 8.4x a distancia
eixos medidos                 24 (nenhum aberto)
MDE do desenho                 0.005119  (= 44 linhas em 8693)
SE por submissao do LB         0.0058    (n_LB = 4277)
prevalencia treino             0.50362
```

## Regras que este mapa deixou

1. **`oracle_pair` não é potencial** — é descorrelação de erros medida com o
   rótulo. Nunca ler como "há X para capturar".
2. **`in-sample` de regra flexível é fabricável** — todo "teto"/"fronteira"
   precisa vir com CV, senão refinar a regra sempre "melhora".
3. **`verdict: entra` de um run não valida o hiperparâmetro testado** — valida
   que o FT bate o CatBoost. Dois deltas de mesma dobra não são duas evidências.
4. **Antes de declarar "há informação não explorada", medir o canal** — não
   propor eixo; `PassengerId`, sobrenome e `Family` foram todos propostos como
   "único eixo aberto" e todos já estavam fechados no próprio `LICOES.md`.
