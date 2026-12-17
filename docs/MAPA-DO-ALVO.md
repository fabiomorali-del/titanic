# Estado do alvo 0.83820 — mapa com números

Data: 2026-12-14
Status: **eixos A–D fechados. Eixo E aberto.**

## O alvo

Top-10 do LB exige **≥ 0.83820**. LB atual **0.82277**. OOF melhor **0.82940**.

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
ALVO      0.83820
TETO C    0.83100
gap       0.00720  <- nenhuma regra de decisao sobre o score atual fecha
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

**Nada. Todos os eixos foram fechados com medição.**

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
modelo 0.82940  ->  P(LB >= 0.83820) = 6.6%  (1 em 15)
precisa p ~ 0.83808 para 50%
```

Submissões são correlacionadas: variar seed move só 3,8% das decisões,
correlação de acerto 0,87. Não são apostas independentes. Mesmo com a variante
mais sortuda e +1 SE de sorte no LB, o teto plausível é ~0.83515 — **0.0030
abaixo do alvo**.

O gap OOF→LB medido (0.82756→0.82277 = −0.0048 = −0.8 SE) é ruído de
amostragem, não shift (AUC treino-vs-teste 0.4822). **Não existe "ajustar para
o LB"**: o LB não tem viés a corrigir.

## A conclusão

O alvo 0.83820 está **fora do alcance com estas 13 colunas**, na fronteira da
evidência acumulada:

```
[PROVADO]    piso de Bayes >= 0.82916 (Jensen; sem premissa)
[PROVADO]    teto de Bayes nao identificavel a partir do dado
             (variancia intra-bin de y e p_b(1-p_b) para qualquer eta interno)
[MEDIDO]     fronteira 0.82940;  teto da alavanca de saida 0.8310 (CV)
[MEDIDO]     0.83872 so sai in-sample (k=320 bins) -- fabricavel, nao real
[FECHADO]    19 eixos, todos com numero (tabela acima + E-1/E-2/E-3)
[ABERTO]     nada
```

O numero do top-10 e' atingivel apenas *in-sample*. A distancia real e'
`0.83820 - 0.83100 = 0.00720`, e nenhuma tecnica sobre estas colunas a fechou
em 19 eixos medidos.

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

O resultado defensável e' **0.82756 OOF / 0.82277 LB** (percentil 99,0 de 2384
equipes), com o caminho até aqui medido e documentado.

## Números de referência

```
piso de Bayes (provado)        0.82916
fronteira empirica             0.82940
teto da alavanca de saida      0.83100
alvo top-10                    0.83820
melhor LB                      0.82277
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
