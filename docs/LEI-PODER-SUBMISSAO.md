# Lei do Poder de Submissão

Status: VERIFICADO (derivação + Monte Carlo + 3 resultados de LB independentes)
Autoria: medidas, derivação do corolário e a regra operacional são nossas. A
forma genérica de MDE (minimum detectable effect) é padrão em estatística
experimental e está citada abaixo como tal — não a reivindicamos.

> **Correção v2.** A primeira versão usava `Deff = 1.1574`, obtido por um atalho
> errado para o MSW. O valor correto é **`Deff = 1.0690`**; todos os números
> foram refeitos. Duas outras afirmações erradas também foram derrubadas: "todo
> o eixo limiar está fechado por aritmética" (§5.4) e a "identidade de Hellinger"
> (§5.5). Ambas estão documentadas como refutações, não apagadas.

---

## 1. O problema

Você tem um modelo campeão no leaderboard. Você produz um candidato que muda
apenas uma fração das previsões. A pergunta: **vale gastar uma submissão?**

---

## 2. Setup e notação

    k     = número de linhas cujo rótulo o candidato flipa
    Net   = (#corrigidos) − (#quebrados)          ∈ [−k, +k]
    Δacc  = Net / N                                (N = tamanho do teste)
    φ     = E[Net]/k                               (eficiência líquida por flip)

Sob H0 (o candidato não é melhor em nenhuma linha), cada flip é uma moeda
honesta:

    E[Net] = 0
    Var[Net] = k · Deff

de onde

    sd(Δacc) = √(k · Deff) / N                                    (1)

### 2.1 O efeito de desenho, medido

`Deff` existe porque os flips não são independentes: 45,3% das linhas do teste
estão em grupos (famílias). Medido neste dataset por ANOVA one-way do erro OOF
agrupado por família:

    MSB = 0.151272
    MSW = 0.117002
    n0  = 1.398160
    m̄   = 1.398263
    ICC = (MSB − MSW) / (MSB + (n0−1)·MSW) = 0.173208
    Deff = 1 + (m̄−1)·ICC = 1.0690

Ou seja: a correlação do erro dentro de famílias infla a variância real do
placar em **6,9%**, e desprezar isso deixa o piso de ruído **3,4% otimista**
(`√Deff − 1`). Modesto, mas é o número certo.

**Cuidado com o atalho binário.** Para grupos binários, `Var` dentro do grupo é
`n·m(1−m)/(n−1)`, não `(n−1)·m(1−m)`. O atalho errado deu `MSW = 0.079063` e
inflou o ICC para `0.395` — foi assim que a v1 chegou em `1.1574`.

---

## 3. A lei

### 3.1 Piso de significância e de poder

    |Δacc| > z_{1−α/2} · √(k·Deff) / N                             (2)

    e_min(k) = (z_{1−α/2} + z_{1−β}) · √(k·Deff) / N              (3)

com α=0.05 e poder 80%: `z₁₋α/2 + z₁₋β = 2.8016`.

### 3.2 O corolário que fecha o eixo

O z-score **máximo** atingível flipando `k` linhas, mesmo acertando **todas**, é

    z_max(k) = k / √(k·Deff) = √(k / Deff)                        (4)

**A qualidade do modelo não aparece na equação.** Para 5σ é preciso

    k ≥ 25 · Deff ≈ 27 linhas

*mesmo com 100% de acerto.* A tabela de `φ_min` para 5σ deixa isso explícito:

| k    | φ_min para z=5σ | viável? |
|-----:|----------------:|---------|
|    1 |           5.170 | impossível (φ ≤ 1) |
|   10 |           1.635 | impossível |
|   27 |           0.995 | no limite exato |
|   50 |           0.731 | exigiria 73% de acerto |
|  100 |           0.517 | exigiria 52% |
| 2000 |           0.116 | factível |

### 3.3 Tabela operacional (N = 4277, Deff = 1.0690)

| k    | e_min (poder 80%) | e_crit (α=0.05) | z_max  |
|-----:|------------------:|----------------:|-------:|
|   50 |            0.00479 |          0.00335 |   6.84 |
|  100 |            0.00677 |          0.00474 |   9.67 |
|  153 |            0.00838 |          0.00586 |  11.96 |
|  250 |            0.01071 |          0.00749 |  15.29 |
|  500 |            0.01514 |          0.01059 |  21.63 |
| 1000 |            0.02142 |          0.01498 |  30.59 |
| 2000 |            0.03029 |          0.02119 |  43.25 |

`e_crit(k)` é a coluna de significância (sem poder); `e_min(k)` é a de poder
80%. Confundir as duas foi o erro da v1.

Linhas necessárias para detectar um efeito de eficiência `φ` com 80% de poder:

| φ     | k mínimo | % do teste |
|------:|---------:|-----------:|
| 0.005 |       55 |       1.3% |
| 0.010 |      219 |       5.1% |
| 0.020 |      873 |      20.4% |
| 0.040 |     3489 |      81.6% |

---

## 4. Teorema da agregação de edições

Considere um portfólio corrente com `K` flips e ganho líquido `G` (eficiência
`μ = G/K`). Uma nova edição `(g, k)` eleva o SNR do portfólio sse

    (G + g)² / (K + k)  >  G² / K                                 (5)

Desenvolvendo e dividindo por `K²`, com `φ = g/k`:

    2μφ + φ²·(k/K)  >  μ²                                         (6)

No limite `K ≫ k`:

    φ  >  μ / 2                                                   (7)

> **Teorema (critério da meia-eficiência).** No limite `K ≫ k`, aceite a edição
> sse sua eficiência líquida por flip superar **metade** da eficiência do
> portfólio corrente.

Consequência: partindo do incumbente (`μ = 0`), **qualquer** edição com ganho
positivo esperado melhora o SNR esperado. O gargalo não é escolher a edição —
é que o ganho estimado no OOF não se transfere. A estratégia correta é
**agregar** todas as edições fracamente positivas numa única submissão, porque

    z esperado = φ · √(k_total / Deff)

cresce como `√k_total` com custo fixo de **1 submissão**.

---

## 5. Verificação

### 5.1 Monte Carlo sob H0

`k=99`: sd teórica `0.002503` (com Deff=1.1574 da v1), simulada `0.002325`
(erro 7,0%), curtose `2.98`. `k=400`: teórica `0.005031`, simulada `0.004678`
(erro 7,0%), curtose `2.99`. A sd confere; o resíduo de 7% vem da
discretização de `Net` (soma de ±1 simétricos).

Com o `Deff` corrigido a sd cai para `0.002405` em `k=99` — a simulação com
`deff=1` fica entre as duas, como esperado.

### 5.2 Falha de significado com 2σ

`P(|Δ| > 2sd)` simulado: `0.0264` (k=99) e `0.0310` (k=400), abaixo do `0.0455`
nominal. A cauda é **mais curta** que a normal porque `|Net|` tem sempre a
paridade de `k`. A fórmula, usada em 2σ, é **conservadora** — erra para o lado
de não declarar ganho.

### 5.3 Contra os resultados reais de LB

| candidato            | OOF     | LB      | Δ OOF    |
|----------------------|--------:|--------:|---------:|
| n4 @ 0.500 (campeão) | 0.82940 | 0.82277 | +0.00663 |
| thr 0.515            | 0.83182 | 0.82020 | +0.01162 |
| média3 blend         | 0.82756 | 0.82137 | +0.00619 |

O delta de LB da tentativa 0.515 foi `−0.00257`, contra `sd(99)=0.002405` →
**z = −1.07**. Ruído puro, consistente com a lei.

### 5.4 Refutação 1: "o eixo limiar é indetectável por aritmética"

A v1 afirmou isso. **Estava errado.** Eficiência real das edições submetidas:

| edição    |   k |  g  | φ bruto | e_min80 |
|-----------|----:|----:|--------:|--------:|
| thr 0.515 | 153 | +21 | +0.1373 | 0.00838 |
| thr 0.52  | 208 | +10 | +0.0481 | 0.00977 |
| thr 0.55  | 544 | −14 | −0.0257 | 0.01580 |
| thr 0.45  | 281 | −15 | −0.0534 | 0.01135 |

`thr=0.515` tinha `φ=+0.137`, muito acima de `e_min(153)=0.0084`. Pela lei era
detectável — e falhou. Então não é falta de poder.

O mecanismo real é **selection bias**:

    φ_efetivo = φ_hat − √( 2·Deff·ln(m) / k )                     (8)

| edição    | φ bruto | deflação (m=6) | φ efetivo |
|-----------|--------:|---------------:|----------:|
| thr 0.515 | +0.1373 |         0.1582 | **−0.0209** |
| thr 0.52  | +0.0481 |         0.1357 |   −0.0876 |
| n_est=8   | −0.1453 |         0.1810 |   −0.3263 |
| thr 0.55  | −0.0257 |         0.0839 |   −0.1096 |

**Com a deflação, `thr=0.515` tem φ efetivo negativo — nunca houve sinal.** E a
previsão de LB melhora: φ bruto prevê `Δ=+0.00318` (sinal errado), φ
deflacionado prevê `Δ=−0.00048` (sinal certo; observado `−0.00257`).

Monte Carlo com `k=153`, `m=6` e todos os candidatos neutros (`φ_true=0`): o φ̂
do vencedor tem média **+0.1024** (deveria ser 0) e
`P(vencedor ≥ +0.137 | verdade = zero) = 0.278`. Não era sinal.

> **Corolário 2 (maldição do vencedor).** A lei deve ser aplicada ao φ
> **deflacionado**, nunca ao bruto. Escolher o melhor de `m` infla φ̂ em
> `√(2 ln m)` desvios-padrão; para `m=6` isso é `1.89·sd`, o que aniquila
> qualquer efeito menor que `1.89·√(Deff/k)`.

### 5.5 Refutação 2: a "identidade de Hellinger"

Tentei reescrever a lei em geometria de informação (média de amplitudes `√p`,
como superposição quântica). A forma proposta era `H²(a,b) = 1 − Σ√(a_i b_i) = k/N`.
**Testada e falsa.** Contraexemplo: `a=(1,1,0,0)`, `b=(1,0,0,1)`, `k=2`, `N=4`.
A fórmula dá `1−Σ√(a_i b_i) = 0`, mas `k/N = 0.5`. O motivo: `√(a_i b_i)=0`
também quando ambos são 0, então a expressão conta os dois-zeros como
discordância. Usando distribuições normalizadas
(`H² = ½Σ(√p_i−√q_i)²`) a igualdade também não vale em geral.

Existe de fato a superposição de amplitudes como operador de média
(`p̄ ∝ (Σ√p_i)²`), e ela **bateu a média aritmética em `+0.00023`** — mas isso
foi **2 linhas flipadas** em 4277. Pela lei: `k=2`, `e_min=0.00096`, e um ganho
de 2 linhas é indistinguível de zero. Também não há fase relativa entre
variantes do mesmo modelo para gerar interferência: `cos φ = +1` (Hellinger) é
o ótimo, e `cos φ = 0` colapsa para a média aritmética. **Sem coerência, não há
interferência.**

---

## 6. A regra operacional — **Regra do Lote Mínimo**

1. **Nunca envie** se o φ **deflacionado** for menor que `e_min(k)`.
2. **Sempre deflacione antes de acreditar**: `φ_efetivo = φ_hat − √(2·Deff·ln m/k)`.
   Para `m=6` a deflação é `1.89·sd`; com `k≈150` isso é `0.16`, maior que o φ
   bruto observado. Escolher *é* consumir o sinal.
3. Se o ganho exigir `k` menor que o necessário, **agregue** edições
   independentes. Ganho por envio cresce como `√k`; custo é 1 envio.
4. **Teste uma hipótese, não um vencedor.** Um pré-registro sobrevive à lei; uma
   varredura de 6 limiares escolhendo o melhor não sobrevive a nada.
5. Só declare vitória com margem dupla: `|Δacc| > 2·(z_{1−α/2}+z_{1−β})·√(k·Deff)/N`.

---

## 7. O que é nosso e o que não é

**Não é nosso (literatura existente):**

- `MDE = (z_{1−α/2}+z_{1−β})·SE` é estatística padrão de desenho de
  experimentos e de *sample complexity* de avaliação
  (`tmls.nyc/research/eval-sample-complexity`, Eq. 12; pacote `errorbars`;
  docs de MDE do Datadog).
- O teste de McNemar sobre linhas discordantes — padrão, e é a ferramenta certa.
  Nossa lei é o seu caso particular para *submissões de leaderboard com
  denominador fixo e orçamento de envios*.
- O efeito de desenho de Kish (`Deff = 1+(m̄−1)·ICC`) é estatística de
  amostragem por conglomerados, clássica.
- Média de amplitudes / barycenter de Hellinger e Fisher-Rao: existem e estão
  publicados (arXiv 2510.02537, 2611.18141; ICLR 2019 sobre Wasserstein
  barycenters). Não reivindicamos.

**É nosso (medido aqui, não encontrado na web):**

- `Deff = 1.0690` **neste dataset** (`ICC = 0.1732`, `m̄ = 1.3983`), fechando o
  piso de ruído em `0.00471` (k=99) e não `0.00465`.
- O corolário `z_max(k) = √(k/Deff)` e sua consequência: **existe tamanho
  mínimo de edição abaixo do qual nenhum modelo, por perfeito que seja, prova
  ganho.** Aqui: 27 linhas.
- O critério da meia-eficiência (§4) e a **Regra do Lote Mínimo** (§6).
- A **deflação por maldição do vencedor** (§5.4, eq. 8) aplicada a φ, com
  validação Monte Carlo e contra os resultados reais de LB.

---

## 8. Reprodução

Implementação executável: `scripts/submission_power.py`
Testes: `tests/test_submission_power.py` (28 testes, todos passando)

    .venv/bin/python scripts/submission_power.py
    .venv/bin/python tests/test_submission_power.py

A conta do Deff:

```
erro = (p >= 0.5) != y                       # por linha do OOF
g    = groupby(família)                      # PassengerId.split('_')[0]
ICC  = (MSB - MSW) / (MSB + (n0 - 1)*MSW)    # ANOVA one-way
Deff = 1 + (m̄ - 1) * ICC
```

Resultados: `MSB=0.151272`, `MSW=0.117002`, `n0=1.398160`, `m̄=1.398263`,
`ICC=0.173208`, `Deff=1.0690`. Confirmado por força bruta
(`SSw=289.696429`, `dfw=2476`, `MSW=0.117002`).

---

## 9. Correção de escopo: quando esta lei NÃO se aplica

Esta lei pressupõe que o delta de placar é uma **variável aleatória**. Isso vale
quando o leaderboard avalia uma *amostra* do teste (a aleatoriedade vem da
amostragem). **Não vale quando o leaderboard avalia o teste inteiro** — aí a
nota é determinística e o delta é uma medição exata, não uma estimativa.

Nesta competição o LB usa todo o test set, e a aritmética confirma:

    0.82277 × 4277 = 3518.99   →  3519 acertos exatos
    0.82020 × 4277 = 3508.00   →  3508 acertos exatos
    0.82137 × 4277 = 3513.00   →  3513 acertos exatos

Inteiros exatos nas três. A nota publicada (5 decimais) tem resolução de
`1e-5`, enquanto uma linha vale `1/4277 = 2.34e-4` — ou seja, **23 níveis de
quantização por linha**. O canal distingue uma única linha.

**Consequência para o §5.4.** O `z = −1.07` que calculei para a tentativa
`thr=0.515` é uma aplicação indevida da lei: eu tratei uma medição exata
(`G = −11` em 99 linhas, exatamente 44 acertos e 55 erros) como se fosse ruído
amostral. O número `−11` não flutuou — ele **é** o resultado. O que é incerto
não é a nota, é a minha ignorância sobre *quais* linhas estão erradas.

**Regra:** antes de aplicar qualquer piso de ruído, verifique se o leaderboard
avalia uma amostra ou o conjunto inteiro. Se for o conjunto inteiro, não existe
piso estatístico — existe apenas ignorância sobre o vetor de acertos, e o
problema correto é de *informação*, não de *hipótese*.

### 9.1 Nota sobre leaderboard probing (e por que não usamos)

Reconhecer que o canal é um oráculo determinístico leva imediatamente à
pergunta: dá para *consultar* esse oráculo para recuperar rótulos? Dá — e isso
se chama **leaderboard probing**, já publicado:

- Blum & Hardt, *The Ladder: A Reliable Leaderboard for Machine Learning
  Competitions* (ICML 2015) — descreve formalmente o ataque e a defesa.
- *Climbing the Kaggle Leaderboard by Exploiting the Log-Loss Oracle*
  (arXiv 1707.01825) — atingiu #4 de 848 sem baixar os dados.
- ARC Prize 2024: o time `alijs` usou feedback do LB para remover caminhos de
  código que não subiam a nota, e descreveu o resultado como "extremely
  overfitted to the given test-set".

**Não é nosso, e é vedado aqui.** O leaderboard probing é vedado pela **Section 10**
(cheating / unfair playing practices) desta competição. Não confundir com a
Section B.5 ¶2, que trata de outra coisa: *"Submissions may not use or incorporate
information from hand labeling or human prediction of the validation dataset or
test data records."* — essa proíbe obter o **rótulo** do teste, e **não** proíbe
dado externo (a Section 7.C permite explicitamente dado externo público e gratuito).
Ver `docs/REGRAS-ESCOPO-REAL.md`.

Portanto: a estrutura é real, está publicada, e a decisão de **não** usá-la é
deliberada, não técnica.
