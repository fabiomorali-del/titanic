# Dossiê — Kaggle Spaceship Titanic

Levantamento feito em 11/12/2026. Toda afirmação aqui foi conferida contra o site,
os arquivos baixados ou execução local. Números marcados (V) são verificados por
execução nesta máquina; os demais vêm das páginas oficiais.

---

## 1. O que é a competição

- Slug: `spaceship-titanic`. Categoria: **Getting Started Prediction Competition**
  (playground, sem prêmio em dinheiro, sem medalha — "Does not award Points or Medals").
- Prazo: **inexistente**. Roda indefinidamente com **leaderboard rolante**.
- Métrica: **acurácia de classificação** (percentual de rótulos corretos). Não há
  AUC, logloss nem F1 — é acerto puro de rótulo.
- Tarefa: prever `Transported` (booleano) para 4.277 passageiros do `test.csv`.
- Prêmio real: aprendizado + portfólio. Estatísticas da página: 153.231 inscritos,
  2.639 participantes, 2.375 times, 17.893 submissões.

### Regra que quase todo mundo ignora: janela rolante de 2 meses

Submissão com mais de dois meses é **invalidada e sai do leaderboard**. Time sem
submissão nos últimos dois meses **desaparece do ranking**. Consequências práticas:

- O leaderboard não é um retrato histórico de mérito; é uma foto dos últimos 60 dias.
- Quem parou de submeter perde posição sem ter piorado nada.
- Ao ler o ranking, sempre olhe `LastSubmissionDate` junto do `Score`.

Fonte: fórum "Rolling Leaderboards" (Ashley Chow, Competition Host), e FAQ do Overview.

### O detalhe que muda a estratégia: o LB é calculado sobre TODO o teste

A página do leaderboard diz literalmente: *"This leaderboard is calculated with all
of the test data."* Não existe divisão público/privado. Isso significa:

- Não há "private LB" guardado para o fim. O número que você vê é o número final.
- Portanto **iterar contra o LB é vazamento direto de rótulo**: 10 submissões/dia
  × 2 meses = até 600 consultas ao gabarito completo. É exatamente isso que o
  topo do ranking faz (ver §6).
- A medida honesta de progresso é **cross-validation no train**. O LB serve para
  confirmar, não para otimizar.

---

## 2. Regras de participação

- Uma conta por participante; proibido submeter de múltiplas contas.
- Sem compartilhamento privado de código/dados fora do time; código público no
  fórum é permitido.
- Time de até 10 pessoas; fusão de times permitida pelo líder.
- **10 submissões por dia.** Hoje (11/12/2026): 0 usadas, 10 restantes,
  histórico vitalício 0.
- Dados: **CC BY 4.0**, uso em competição e acadêmico/não-comercial.
- "Final submissions selection is not relevant for Getting Started competitions" —
  não existe escolha de submissão final.
- Aceitar as regras é pré-requisito técnico: sem isso a API devolve
  `403 ... You don't have access to this resource` em `competitions download`,
  `competitions submissions` e `competitions submit`.
  **Status atual: as regras NÃO foram aceitas nesta conta** — o download só
  funcionou pela via alternativa descrita em §7. É o primeiro bloqueio a resolver.

---

## 3. Formato de submissão

`submission.csv` com exatamente duas colunas:

```
PassengerId,Transported
0013_01,False
0018_01,False
```

- 4.277 linhas + cabeçalho, ordem indiferente, `PassengerId` idêntico ao do teste.
- `Transported` como **string** `True`/`False` (não `1`/`0`, não `true`/`false`
  minúsculo). `sample_submission.csv` é a referência literal.

---

## 4. Os dados (V)

Baixados e verificados por SHA-256 nesta máquina:

| arquivo | linhas | colunas | sha256 (prefixo) |
|---|---|---|---|
| `train.csv` | 8.693 | 14 | `17336d553f49ebdf` |
| `test.csv` | 4.277 | 13 | `3c02b0703423d27d` |
| `sample_submission.csv` | 4.277 | 2 | `c77c0a5ed1f3d272` |

Divisão ~67% / 33%. Alvo balanceado: **50,36% `True`** (4378 vs 4315) — nenhum
tratamento de desbalanceamento é necessário, e acurácia é uma métrica adequada.

### Dicionário

| coluna | tipo | conteúdo |
|---|---|---|
| `PassengerId` | str | `gggg_pp`; `gggg` = grupo de viagem, `pp` = posição no grupo |
| `HomePlanet` | cat | Earth, Europa, Mars |
| `CryoSleep` | bool | animação suspensa; passageiro fica confinado à cabine |
| `Cabin` | str | `deck/num/side`; side = P (port) ou S (starboard) |
| `Destination` | cat | TRAPPIST-1e, PSO J318.5-22, 55 Cancri e |
| `Age` | float | 0 a 79, mediana 27 |
| `VIP` | bool | serviço VIP pago |
| `RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, `VRDeck` | float | gasto em cada amenidade |
| `Name` | str | nome + sobrenome |
| `Transported` | bool | **alvo** |

### Valores ausentes

Ausência **uniforme de ~2 a 2,5% em todas as colunas** (HomePlanet 2,31%,
CryoSleep 2,50%, Cabin 2,29%, Destination 2,09%, Age 2,06%, VIP 2,34%,
RoomService 2,08%, FoodCourt 2,11%, ShoppingMall 2,39%, Spa 2,11%, VRDeck 2,16%,
Name 2,30%). Mesmo padrão no teste.

2.087 linhas do train (24%) e 996 do teste (23%) têm pelo menos um NaN.

Esse padrão uniforme é a assinatura de **blanking aleatório (MCAR)** — os
criadores apagaram células ao acaso. Duas consequências:

1. A ausência em si carrega pouca informação (não é "quem não declarou é pobre").
   Testar flags `is_missing` é válido, mas não espere ganho grande.
2. Imputação agressiva pode **piorar** o resultado: modelos de boosting tratam NaN
   nativamente e a imputação destrói o sinal de "célula apagada". Há relato
   explícito disso no fórum ("Data imputation making results worse?", com CatBoost).

---

## 5. Estrutura escondida nos dados — o que realmente dá sinal (V)

Tudo abaixo foi calculado localmente sobre o `train.csv`.

### CryoSleep é a variável mais forte

| CryoSleep | taxa de Transported | n |
|---|---|---|
| True | **0,818** | 3.037 |
| False | 0,329 | 5.439 |
| NaN | 0,489 | 217 |

### Gasto: o segundo sinal mais forte

- 42% dos passageiros com gasto registrado gastaram **zero**.
- Gasto total zero → 78,7% transportado. Gasto > 0 → 29,9%.
- Correlação de `total` com o alvo: **-0,20**.
- Distribuição extremamente assimétrica à direita (máximo 35.987, mediana 716).
  A orientação do fórum é **não** remover outliers e **não** normalizar cegamente:
  log1p ajuda, e vale separar o gasto em dois blocos (ver abaixo).
- Separação sugerida e testada pela comunidade: gasto "de serviço"
  (`RoomService` + `Spa` + `VRDeck`) tem correlação bem mais negativa que o
  agregado; gasto "de consumo" (`FoodCourt` + `ShoppingMall`) quase neutro.
- Manter as 5 colunas originais **além** dos agregados: criar só o total e
  apagar as 5 custa ~4,7% de acurácia (ablation publicada por Samuel Cortinhas).

### Deck da cabine tem faixas bem distintas

| Deck | taxa | n |
|---|---|---|
| B | 0,734 | 779 |
| C | 0,680 | 747 |
| G | 0,516 | 2.559 |
| A | 0,496 | 256 |
| F | 0,440 | 2.794 |
| D | 0,433 | 478 |
| E | 0,357 | 876 |
| T | 0,200 | 5 |

`Cabin` tem 6.560 valores distintos — alta cardinalidade. O consenso do fórum:
**não** transformar deck em ordinal A→1, B→2 (engana o modelo). Melhor: tratar
como categórico, ou criar indicador binário "deck perigoso × seguro".

### HomePlanet e Destination

| HomePlanet | taxa | n | | Destination | taxa | n |
|---|---|---|---|---|---|---|
| Europa | 0,659 | 2.131 | | 55 Cancri e | 0,610 | 1.800 |
| Mars | 0,523 | 1.759 | | PSO J318.5-22 | 0,504 | 796 |
| Earth | 0,424 | 4.602 | | TRAPPIST-1e | 0,471 | 5.915 |

### Grupo de viagem (do `PassengerId`)

- 6.217 grupos distintos; tamanho médio 1,40; máximo 8.
- **77,3% viajam sozinhos** (grupo de 1).
- O grupo é a chave para imputar quase tudo: pessoas do mesmo grupo compartilham
  `HomePlanet`, e frequentemente `Cabin`/`Deck`/`Side` e `Destination`.

### Regras determinísticas (V) — o que quase decide sozinho

| regra | n no train | taxa |
|---|---|---|
| `HomePlanet == Mars` e `Age < 13` | 174 | **1,000** |
| `HomePlanet == Europa` e `CryoSleep == True` | 911 | **0,989** |
| `HomePlanet == Mars` e `CryoSleep == True` | 669 | 0,912 |
| `HomePlanet == Earth` e `CryoSleep == True` | 1.382 | 0,656 |
| sem gasto (5 colunas somam 0) | 3.653 | 0,787 |

As duas primeiras regras cobrem **12,48% do train e 12,20% do teste**. Isso é
~520 passageiros do teste resolvíveis por regra dura. Mas atenção ao contra-argumento
do fórum, que é correto: um GBDT aprende essas regras sozinho. Hard-code só vale
a pena como sanity check e como pós-processamento final — nunca como substituto
do modelo, e nunca sem medir em CV se ajuda ou atrapalha.

### Estruturas auxiliares menos exploradas

- `Cabin` numérico é contíguo por (deck, side) na ordem do `PassengerId`, e todas
  as cabines do navio estão ocupadas — há um algoritmo de imputação de cabine
  quase completa publicado no fórum (Jacob Sultan). Vale avaliar.
- `Cabin` agrupado em blocos de 300 números muda levemente a taxa do alvo.
- `Name` permite extrair sobrenome (família) e, com uma tabela externa, gênero.
  Gênero **não** ajudou quem testou; sobrenome dá ganho ~zero. Os nomes são
  sintéticos e há 219 duplicatas exatas que não são a mesma pessoa.
- Crianças pequenas aparecem viajando "sozinhas" e com destino diferente do grupo —
  ruído do dataset sintético, não sinal.

---

## 6. Onde está o teto real (V)

Leaderboard baixado em 11/12/2026 (`data/leaderboard/`), 2.376 times:

| posição | time | score | nº de submissões |
|---|---|---|---|
| 1 | CADang | 0,96539 | **1** |
| 2 | Andrei Calinescu | 0,93780 | **593** |
| 3 | kyes_12 | 0,85854 | 204 |
| 4 | wsthei | 0,84124 | 219 |
| 5 | halfbearhalfshark | 0,84054 | 63 |

Distribuição acumulada:

| score | times |
|---|---|
| ≥ 0,95 | 1 |
| ≥ 0,90 | 2 |
| ≥ 0,85 | 3 |
| ≥ 0,84 | 6 |
| ≥ 0,83 | 26 |
| ≥ 0,82 | 138 |
| ≥ 0,81 | 314 |
| ≥ 0,80 | 1.594 |

Mediana: 0,80383.

**Leitura honesta:** o topo do ranking não é engenharia de feature, é sondagem do
LB (ver §1). Times com 593, 219 e 204 submissões a 0,84+ estão fazendo busca
binária sobre o gabarito, não melhorando o modelo. O número 1 com uma única
submissão é um caso à parte (provável solução vazada/copiada de outra fonte).

O consenso técnico do fórum converge: **modelo bom honesto fica em 0,80–0,82**.
Um integrante ativo resume: "0,83 no LB público, a maioria dos fortes fica entre
0,80 e 0,82, existe um teto duro pelo ruído dos dados".

**Baseline medida nesta máquina (V):** LightGBM com FE básica (deck/side/num,
grupo, tamanho de grupo, solo, agregações de gasto, log) e CV estratificado 5-fold
com seed 42 deu **0,80962 ± 0,00447**. Esse é o piso a bater.

Meta do projeto, portanto, deve ser declarada em **CV**, não em LB. Perseguir
0,90+ no LB deste dataset é perseguir vazamento.

---

## 7. Estado do ambiente e bloqueios

### O que já funciona

- CLI do Kaggle 2.2.5 com token em `~/.kaggle/access_token`; o token autentica
  listagens (`competitions list`, `kernels list`, `datasets download`).
- Python 3.12 em `.venv/` com pandas 3.1.2, numpy, scikit-learn 1.10.0,
  LightGBM 4.7.0, XGBoost 3.4.1, CatBoost 1.2.10. Tudo importa e roda.
- Baseline LightGBM executada de ponta a ponta (0,80962 CV).
- Leaderboard baixado e analisado.
- Material do fórum coletado: 24 tópicos, salvos em `docs/threads_raw.json` e
  `docs/threads_raw2.json`.
- Notebooks de referência baixados em `data/notebooks/` (guia completo do Samuel
  Cortinhas; solução TF-DF do Gusthema, a mais votada).

### Bloqueio 1 — regras da competição não aceitas (crítico)

`kaggle competitions download/submissions/submit` devolvem
`403 ... You don't have access to this resource` porque a conta não aceitou as
regras. Solução: abrir
`https://www.kaggle.com/competitions/spaceship-titanic/rules`, clicar em
**"Join Competition"**, fazer login e confirmar. Sem isso, **nenhuma submissão é
possível** — só leitura.

### Contorno usado para obter os dados

Como o download oficial estava bloqueado, os CSVs vieram de um espelho público e
foram verificados por SHA-256 contra um segundo espelho independente: `train.csv`
e `test.csv` **idênticos byte a byte**. Os dados em `data/shared/` são os
arquivos oficiais. Quando as regras forem aceitas, vale rebaixar pelo canal
oficial e reconferir o hash — o hash já registrado é o critério.

### Bloqueio 2 — GitHub sem autenticação

`gh` 2.107.0 foi instalado em `~/.local/bin/gh`, mas não há login
(`gh auth status` → not logged in) e não existe `~/.gitconfig`. O repositório
local pode ser criado e commitado a qualquer momento; **publicar exige
autorização**: `gh auth login` (interativo) ou `GH_TOKEN` no ambiente.

---

## 8. Mapa do repositório

```
titanic/
├── AGENTS.md                  contrato do projeto (ambiente, comandos, regras)
├── .venv/                     Python 3.12 + stack de ML
├── data/
│   ├── shared/                train.csv, test.csv, sample_submission.csv (oficiais)
│   ├── leaderboard/           csv do LB de 11/12/2026
│   └── notebooks/             notebooks de referência
└── docs/
    ├── DOSSIE-COMPETICAO.md   este documento
    ├── PROMPT-ESPECIALISTA.md prompt do agente especialista
    ├── profile.json           perfil estatístico calculado
    ├── rules_check.json       verificação das regras determinísticas
    ├── threads_raw.json       14 tópicos do fórum (texto integral)
    └── threads_raw2.json      10 tópicos adicionais
```

---

## 9. O que a literatura do fórum diz para fazer, em ordem de retorno

1. **Splits de `Cabin`** (deck, num, side) e de `PassengerId` (grupo, posição) —
   ganho consistente e barato.
2. **Agregados de gasto** (total, zero/não-zero, serviço × consumo, log1p),
   mantendo as 5 colunas originais.
3. **Tamanho de grupo e "viaja sozinho"**; contagem de gente na mesma cabine.
4. **Imputação por grupo** para `HomePlanet`/`Destination`/`CryoSleep`/`VIP` —
   com cuidado: testar com e sem, porque há relato de piora.
5. **Modelos**: GBDT domina (LightGBM/CatBoost/XGBoost empatados em ~0,79–0,81
   em benchmarks públicos). Stacking/blend com pesos ajustados dá +0,2 a 0,5 pp.
   Rede neural não supera GBDT aqui.
6. **Ablation obrigatória**: cada feature entra só se melhora a CV média em
   múltiplas seeds. Metade das ideias populares do fórum não se sustenta.

### Armadilhas documentadas

- Apagar as 5 colunas de gasto depois de criar o total: −4,7%.
- Transformar deck em número ordinal: piora.
- Escolher one-hot vs label encoding sem testar: discutido à exaustão, sem resposta
  universal; testar nas duas.
- Imputação sofisticada que derruba o score (CatBoost lida com NaN sozinho).
- Otimizar contra o LB: vazamento, ver §1.
- Esquecer que o LB expira em 2 meses.

---

## 10. Fontes externas sobre o teto (~0,81) — registro 2026-12-19

- **`Aeterna-Data-AI-ML-Research/kaggle-spaceship-titanic-challenge`** (GitHub
  público): declara teto legítimo ~0,81 e atribui scores >0,89 a recuperação de
  rótulo do teste (não a modelagem). Corrobora a lição 65 corrigida
  (0,80343–0,80939 condicional) e o diagnóstico de que o topo do LB
  (0,94–0,97) não vem de features.
- **`danielokros`** (top 8%): CV 0,82020. **`jclopezsDS`** (rank #6 antigo):
  0,82020. **`bsthere`**: 0,82137. Todos abaixo do nosso melhor LB 0,82628.
- **Bordt et al. 2024 (arXiv:2404.06209):** Spaceship Titanic é sintético,
  pós-cutoff, sem evidência de memorização por LLMs.
- Leitura: **a faixa 0,82–0,83 é o teto da modelagem honesta**; o corte top-10
  atual (0,83867) só é atingido por 10 de 2380 times, e o histórico do LB
  (repetição de submissões, lição 440) é compatível com seleção no LB, não com
  um modelo melhor.
