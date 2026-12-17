# Escopo REAL da regra que o projeto chamou de "B.5"

Data: 2026-12-17. Fonte primária: `docs/regras/verbatim-spaceship-titanic-rules-2026-12-17.md`
(sha256 `bc3fdf04…`, extraído de https://www.kaggle.com/competitions/spaceship-titanic/rules
em 2026-12-17; a página é renderizada por JS, o texto foi obtido via leitor de página).

Motivo do documento: o projeto repetiu em 5 lugares que "informação externa é proibida pela
regra B.5". **Isso está errado.** A regra proíbe uma coisa muito mais estreita, e a leitura
generalizada bloqueou ferramentas legítimas.

---

## 1. O que a regra diz, literalmente

A cláusula fica em **Section B (General Competition Rules), item 5 (COMPETITION ENTRY)**,
segundo parágrafo (linha 96 do verbatim). Não existe sub-item "b" — "B.5" é o endereço da
seção, não da alínea.

> **Submissions may not use or incorporate information from hand labeling or human prediction
> of the validation dataset or test data records.**

E é só isso. Duas coisas, ambas sobre **rótulo de linha do teste**:

1. `hand labeling` dos registros do teste;
2. `human prediction` dos registros do teste.

---

## 2. O que a regra NÃO proíbe (e o projeto tratou como proibido)

### 2.1 Dado externo — explicitamente PERMITIDO (Section 7.C, linha 118)

> **_External Data_. You may use data other than the Competition Data ("External Data") to
> develop and test your Submissions. However, you will ensure the External Data is publicly
> available and equally accessible to use by all participants of the Competition for purposes
> of the competition at no cost to the other participants.**

Condição única: público, igualmente acessível, sem custo. Nada mais.

O projeto escreveu, em 3 lugares, que dado externo violaria B.5:

- `docs/MAPA-DO-ALVO.md:161` — "informacao externa sobre os passageiros. Isso viola a regra B.5"
- `docs/LICOES.md:3048` — "exigiria informacao externa ao dataset -- proibido pela regra B.5"
- `docs/RODADA-2026-12-14.md:96` — "O único mecanismo que produz 148 erros sem informação
  externa é o modelo ver o que não vemos"

**Correção:** dado externo público é permitido. O que 5b proíbe é obter o **rótulo** por
trabalho humano. As duas coisas foram fundidas numa só e o resultado foi bloquear o eixo
inteiro de dado externo, que é o único caminho que a Section 7.C regula em vez de vedar.

### 2.2 Código público de outros competidores — PERMITIDO (Section 8.B, linha 124)

> **_Public Code Sharing_. You are permitted to publicly share Competition Code**, provided that
> such public sharing does not violate the intellectual property rights of any third party. If
> you do choose to share Competition Code or other such code, you are required to share it on
> Kaggle.com on the discussion forum or notebooks associated specifically with the Competition
> for the benefit of all competitors.

E Section 8.C (linha 126): usar código open source é permitido, desde que sob licença
OSI-aprovada que não limite uso comercial.

### 2.3 Ferramentas de AutoML — PERMITIDO (Section A.1, linha 62)

> Individual participants and Teams **may use automated machine learning tool(s) ("AMLT")**
> (e.g., Google AutoML, H2O Driverless AI, etc.) to create a Submission, provided that the
> participant or Team ensures that they have an appropriate license to the AMLT.

### 2.4 Regras duras derivadas do train — PERMITIDO

A interpretação oficial da Kaggle (staff `inversion`, tópico 130527) sobre essa mesma cláusula:

> **BAD**, since this in no way generalizes: `if file_name == '123.json': answer = [1, 2, 3]`
> **OKAY**, since this can be applied to any new dataset: `if num_red_cells > 7: answer = ...`

Ou seja: regra que generaliza pode ser escrita à mão. Só o lookup por identidade da linha é
vedado. As regras determinísticas deste projeto (`Mars & Age<13 → 1`, `Europa & Cryo → 1`)
são do tipo OKAY.

---

## 3. O que a regra proíbe de fato — e o projeto acertou

| item | veredito | base |
|---|---|---|
| Rotular à mão linhas do teste | **proibido** | Section 5, ¶2 (`hand labeling`) |
| Inferir rótulo do teste por raciocínio humano linha a linha | **proibido** | Section 5, ¶2 (`human prediction`) |
| Usar arquivo de respostas / gabarito vazado | **proibido** | Section 5, ¶2 + Section 10 |
| Leaderboard probing (submeter para extrair bits do gabarito) | **proibido** | Section 10 (linha 138), não a 5b |

Sobre leaderboard probing: a 5b **não** cobre isso (probing não é "hand labeling" nem "human
prediction"). O que cobre é a Section 10:

> Competition Sponsor reserves the right to disqualify any participant ... if the Competition
> Sponsor reasonably believes that the participant has attempted to undermine the legitimate
> operation of the Competition by **cheating, deception, or other unfair playing practices**.

A recusa do projeto ao LB probing continua **correta** — só estava citando a cláusula errada.
Isso importa porque, citando a cláusula errada, o projeto também vedou o que a cláusula certa
permite.

---

## 4. O que a leitura errada custou — medido, não suposto

### 4.1 O stack de 4 variantes TabPFN nunca foi testado, e é melhor

O projeto mediu, para fusão de modelos:

- FT × CatBoost (4 fórmulas) → `w_ft = 1.00`, blend piora (`LICOES` #148)
- stacking de 2ª camada com meta-modelos → "significativamente PIOR" (`LICOES` #175)

Nunca mediu a fusão que o notebook público de maior score usa: **stack logístico de 4
variantes do MESMO modelo** (frozen / ft / ftrefit / ft_long_ne2), cada uma um ponto diferente
da direção de fine-tuning.

Medido agora, sobre o dataset público `taeyangg4/spaceship-titanic-tabpfn-member-predictions`
(CC BY 4.0, 70 downloads, **sem coluna de rótulo** — verificado: 0 ocorrências de
"transported" nos dois CSVs):

```
membros (acc OOF individual, 8.693 linhas):
  frozen       0.826182
  ft           0.827332
  ftrefit      0.826987
  ft_long_ne2  0.829748

stack logístico nested (mesmas 5 dobras do autor):
  stack4 nested OOF acc = 0.831128
  pesos: [-0.140, -0.505, +0.744, +0.901]

nosso campeao (nest4)          = 0.829403
```

Delta `+0.001725`. **Mas o teste pareado não sustenta:**

```
linhas em disputa = 497
stack4 acerta 256 | nosso acerta 241
binomial H0=moeda: p = 0.5301
```

`p=0.53` é indistinguível de moeda. O `+0.0017` é **ruído amostral**, exatamente o padrão que a
`LICOES` #223 descreve ("sorte de variante"). Não é um ganho provado.

O que **é** informação nova: a estrutura de pesos (`-0.14`, `-0.50`, `+0.74`, `+0.90`) mostra
que o stacker **extrapola na direção do fine-tuning** — desconta as versões curtas e aposta nas
longas. Isso é um mecanismo, e o projeto nunca o testou. É uma hipótese acionável, não um
resultado.

Referência externa do autor: LB **0.82604** com esse arquivo (12 submissões totais). Nosso LB
é 0.82277. No LB de hoje (2.380 times), 0.82604 = rank ~74; 0.82277 = rank ~143.

### 4.2 O `validation_split_ratio` do projeto NÃO tem o viés que o notebook deles corrigiu

O notebook público registra: "Early stopping on the scored fold inflated accuracy by ~0.004;
it was found and **removed**." Verifiquei o nosso `colab_job/job.py:236`:

```python
m.fit(Xtr.iloc[tri], y[tri])          # so' a dobra de treino
p[vai] = m.predict_proba(Xtr.iloc[vai])[:, 1]
```

O `fit` recebe apenas a dobra de treino e não passa `X_val`; logo o `validation_split_ratio=0.2`
corta **de dentro da dobra de treino**. A dobra pontuada nunca é vista pelo early stopping.
**O nosso desenho está limpo nesse eixo** — bom, e vale registrar para não "corrigir" o que não
está quebrado.

Ressalva menor (não medida): esse corte interno de 20% é aleatório, não por grupo. Irmãos podem
cair dos dois lados do early stopping. É otimismo pequeno, de outra natureza.

---

## 5. Divergência de desenho de CV — registrada, não resolvida

O projeto usa `StratifiedKFold` (separa linha) e o notebook público usa `StratifiedGroupKFold`
(separa grupo de viagem). O projeto testou a diferença (`LICOES` #41, `src/groupkfold_probe.py`)
com **CatBoost**: delta médio `-0.00046`, McNemar p `0.19 / 0.86 / 0.56` → sem vazamento.

Números que eu medi agora, independentes do modelo:

```
grupos no train 6217 | no test 3063 | compartilhados: 0
linhas em grupo de tamanho >1 no train: 3888 (44.7%)
StratifiedKFold(5, seed42): validacao com irmao de grupo no treino = 3516/8693 = 40.4%
  seeds 42 / 7 / 2024: 40.4% / 40.3% / 40.0%
test com grupo no train: 0 / 4277
```

**40% das linhas de validação têm um irmão no treino; no teste essa exposição é 0%.** É um
descasamento real de desenho, e a medição com CatBoost não cobre o FT. Não afirmo que infla —
`LICOES` #41 mediu que não infla para CatBoost — mas o número de 40% é o que deveria estar no
dossiê ao lado do "gap CV-LB é ruído".

---

## 6. Inventário: bloqueado vs. liberado

| ferramenta | situação real | observação |
|---|---|---|
| Rotular teste à mão | **VEDADO** | Section 5 ¶2 |
| Gabarito / arquivo de respostas | **VEDADO** | Section 5 ¶2 + 10 |
| LB probing | **VEDADO** | Section 10 (não a 5b) |
| Dado externo público e gratuito | **LIBERADO** | Section 7.C, com a condição de acesso igual |
| Notebook / código público de outro time | **LIBERADO** | Section 8.B; exigir licença OSI (8.C) |
| Datasets públicos do Kaggle (ex. predições OOF) | **LIBERADO** | 7.C + licença CC BY 4.0 |
| AutoML (AutoGluon, H2O, AutoML) | **LIBERADO** | Section A.1 |
| Regra dura que generaliza, escrita à mão | **LIBERADO** | interpretação oficial Kaggle |
| Pós-processamento, threshold, stacking, blend | **LIBERADO** | nenhuma cláusula toca nisso |
| Modelos pré-treinados / foundation models | **LIBERADO** | 8.C, se licença OSI |

### Ponto de atenção sobre o próprio repositório

`https://github.com/fabiomorali-del/titanic` é **público** (HTTP 200, 287 arquivos) e contém
7 `submission.csv`, 1 CSV de leaderboard e `outputs/tabpfn_ft_s42_f0f1_test.csv`. A Section 8.B
diz que código da competição, se compartilhado, deve ir para o fórum/notebooks do Kaggle. Isso
não é violação de 5b (não são rótulos), mas é um desalinhamento com 8.B que vale decidir
conscientemente — não é uma questão de honestidade do resultado.

---

## 7. Regra operacional que sai deste documento

1. **Nunca citar cláusula de memória.** Antes de dizer "proibido", abrir o texto literal e
   copiar a linha. Este documento existe porque 5 arquivos repetiram uma paráfrase errada.
2. **Separar as duas proibições.** "Não posso obter o rótulo do teste" ≠ "não posso usar nada
   de fora do dataset". A primeira é 5b; a segunda não existe.
3. **`p=0.53` não é ganho.** O stack de 4 membros deu `+0.0017` e não sobreviveu ao binomial
   nas 497 linhas em disputa. Registrar como hipótese, não como resultado.
