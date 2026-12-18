# A fronteira do corte — o que o número exige

**Data:** 2026-12-18
**Conclusão:** o gargalo é **mu** (acertos), não rho (spread) nem N (lotes).
Números medidos, não estimados.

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
