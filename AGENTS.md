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

### Visibilidade do remoto: PUBLICO desde 2026-12-17 (autorizado)

O repositorio `fabiomorali-del/titanic` e **PUBLICO** desde 2026-12-17, apos
autorizacao **explicita e por escrito** do usuario. A regra anterior ("privado
por padrao") fica registrada como historico: qualquer nova troca de
visibilidade continua exigindo autorizacao explicita a cada vez, e nunca por
iniciativa propria.

Pre-flight executado antes de publicar (repetir em qualquer publicacao futura):

```bash
# 1. segredos no working tree
git grep -n -I -E "gho_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY|KGAT_"
# 2. segredos em TODO o historico (git grep aceita varios revs)
git grep -n -I -E "gho_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY" $(git rev-list --all)
#    controle positivo obrigatorio (prova que o scanner funciona):
git grep -l "Transported" $(git rev-list --all) | wc -l    # deve ser > 0
# 3. dados e venv fora do indice
git ls-files | grep -E "^(data/|\.venv/)"                  # deve ser vazio
# 4. verificacao anonima apos publicar
curl -s https://api.github.com/repos/fabiomorali-del/titanic | grep -o '"private": *[a-z]*'
```

Resultado do pre-flight de 2026-12-17: 260 arquivos, 123 commits, **zero
credenciais**, zero e-mails pessoais, `data/` e `.venv/` nao versionados,
`.git` com 18 MB.

Sobre a Section 8.B (`docs/REGRAS-ESCOPO-REAL.md`): ela pede que codigo da
competicao, **se** compartilhado, va para o forum/notebooks do Kaggle. O repo
publico e um desalinhamento consciente e aceito pelo usuario, registrado aqui —
nao e violacao da Section 5 ¶2 (nao ha rotulo do teste em lugar nenhum).

## REGRA PERMANENTE: teto não existe enquanto houver solução melhor

Enquanto existir **uma pessoa, time ou artefato público** com resultado melhor
que o nosso, está provado que aquele resultado é alcançável. A partir de agora,
neste projeto:

- **Proibido** usar "teto", "limite", "piso de Bayes", "não dá", "o dado não
  permite" como argumento para parar de procurar ou encerrar a tarefa.
- Todo limite que eu calcular é **estimativa sob premissas**. Se alguém está
  acima dele, as premissas estão erradas — revisar as premissas, não defender o
  número.
- Antes de dizer "não dá": mostrar o que já foi medido (com a linha de saída),
  o que resta no escopo, e o que resta fora do escopo e por quê.
- Só declarar esgotado quando o esgotamento for **do escopo** (regra, licença,
  ética) — e nesse caso dizer explicitamente que a via existe e por que não a uso.
- Se o usuário afirmar que existe solução melhor, **assumir que ele está certo**
  e procurar o que ainda não foi feito. Não repetir o argumento que ele rejeitou.

Isso não relaxa honestidade: continua proibido inventar número, apresentar
estimativa como medição, ou copiar resultado de terceiro sem citar. Ver
`docs/LICOES.md` #324 (a lição que originou a regra) e
`~/.config/opencode/AGENTS.md` (versão global, vale em todos os projetos).
