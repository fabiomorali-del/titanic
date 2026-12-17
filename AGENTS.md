# AGENTS.md — Spaceship Titanic

Contrato do projeto. Vale para qualquer agente que trabalhe aqui.

## Objetivo

Resolver a competicao Kaggle **Spaceship Titanic** (`spaceship-titanic`) com uma
solucao honesta: prever `Transported` para os 4.277 passageiros de `test.csv`,
medindo progresso em validacao cruzada, nunca sondando o leaderboard.

Leia `docs/DOSSIE-COMPETICAO.md` antes de qualquer proposta. Ele tem as taxas do
alvo por feature, as regras deterministicas verificadas, o mapa do leaderboard e a
lista de armadilhas — tudo conferido nesta maquina.

## Ambiente

```bash
cd "/media/fabio/NVME Dados/Projetos/titanic"
.venv/bin/python -c "import pandas, sklearn, lightgbm, catboost, xgboost"
```

- Python 3.12 em `.venv/`. pandas 3.1.2, numpy, scikit-learn 1.10.0,
  LightGBM 4.7.0, XGBoost 3.4.1, CatBoost 1.2.10.
- Instalar pacote novo: `uv pip install --python .venv/bin/python <pkg>`.
- Nao usar o python do sistema: ele nao tem o stack.

## Dados

| arquivo | linhas | sha256 |
|---|---|---|
| `data/shared/train.csv` | 8.693 + cabecalho | `17336d553f49ebdf6ecb266d2b5d3746e5dd308445f7c7864141c4f28d2a88d0` |
| `data/shared/test.csv` | 4.277 + cabecalho | `3c02b0703423d27d51a657a111b15a37b8d03b3c1de325e3a1e6b26f6572fc88` |
| `data/shared/sample_submission.csv` | 4.277 + cabecalho | `c77c0a5ed1f3d2728d6add6079266a543d12755aebaf00f230ff1966b364ebed` |

Confira o hash antes de treinar. Dado trocado invalida todo resultado anterior.

Os CSVs vieram de espelho publico (o download oficial estava bloqueado por falta
de aceite das regras) e foram verificados byte a byte contra um segundo espelho
independente. Sao os arquivos oficiais.

## Kaggle CLI

- Token em `~/.kaggle/access_token`, CLI 2.2.5, autentica listagens.
- **Bloqueio:** as regras da competicao nao foram aceitas, entao `download`,
  `submissions` e `submit` devolvem `403`. Desbloqueio em
  `https://www.kaggle.com/competitions/spaceship-titanic/rules` -> Join Competition.
- Limite: **10 submissoes/dia**. O leaderboard e calculado sobre todo o teste
  (nao ha private LB), entao cada submissao e uma consulta ao gabarito.

## Regras de trabalho

1. **CV e a medida de progresso.** LB serve para confirmar, nunca para otimizar.
2. **Feature nova so entra com ablation medida em 3+ seeds.** Delta menor que o
   desvio entre seeds e ruido.
3. **Validar `submission.csv` localmente antes de submeter**: 4.277 linhas,
   `PassengerId` batendo 1:1, `Transported` como string `True`/`False`.
4. **Report separa VERIFICADO de INFERIDO**, com a linha literal de saida que
   prova cada ganho.
5. **Nunca inventar numero.** Se nao mediu, diga que nao mediu.

## Baseline de referencia

LightGBM com FE basica (deck/side/num, grupo, tamanho de grupo, solo, contagem na
cabine, agregados de gasto, log1p, categorias nativas), StratifiedKFold 5 com
shuffle e seed 42:

```
CV media: 0.80962 +/- 0.00447
```

Esse e o piso. Qualquer proposta precisa bater esse numero nas mesmas condicoes.

## Estrutura

```
src/            codigo (a criar: eda.py, features.py, cv.py, train.py, predict.py)
reports/        artefatos de medicao (ablation.csv, models.csv, reports de submissao)
submission.csv  gerado, nao versionado
data/shared/    dados oficiais (nao versionar; reproduzivel por hash)
docs/           dossie, prompt do especialista, perfis e textos do forum
```

## Git

- `gh` 2.107.0 em `~/.local/bin/gh`, **sem autenticacao**. Criar repo local e
  commitar e livre; publicar exige autorizacao explicita do usuario.
- Nao versionar `data/`, `.venv/`, `submission.csv`.

### Visibilidade do remoto: PRIVADO por padrao

O repositorio `fabiomorali-del/titanic` e **PRIVADO**. Publicar (tornar publico)
exige autorizacao **explicita e por escrito** do usuario, a cada vez. Nunca
trocar a visibilidade por iniciativa propria, mesmo para "compartilhar" um
resultado.

Motivo, alem da preferencia do usuario: a Section 8.B das regras da competicao
(`docs/REGRAS-ESCOPO-REAL.md`) exige que codigo da competicao, se compartilhado,
va para o forum/notebooks do Kaggle — nao para um repo pessoal. Manter privado
evita esse desalinhamento.

Verificacao (deve devolver `PRIVATE` e `404` em acesso anonimo):

```bash
gh repo view fabiomorali-del/titanic --json visibility,isPrivate
curl -s -o /dev/null -w "%{http_code}\n" https://api.github.com/repos/fabiomorali-del/titanic
```
