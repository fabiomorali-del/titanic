# Spaceship Titanic — repo de trabalho

Competição Kaggle `spaceship-titanic`. Regra central do projeto: **CV decide,
LB confirma**. O LB desta competição é calculado sobre todo o teste, então cada
envio é uma consulta ao gabarito e não pode ser usado para escolher feature.

## Estado congelado (2026-12-12)

- Modelo: CatBoost 600 iters / lr 0.05 / depth 6 / l2 3.0, média de
  probabilidades de 5 seeds, `tau = 0.5`, sem pós-processamento.
- Features: `BASELINE_GROUPS` (16 colunas) de `src/features.py`.
- Submissão enviada: ref 59729746, LB 0.80617, `submission.csv` sha256
  `13c1698d4c0cbf63b93a716b3902f3ce7958724ac9abb89d4fe4e10a7e8d2e0e`.
- Configuração completa: `reports/final-freeze-2026-12-12.json`.
- Poder do desenho: MDE80 = 0.00341 ingênuo / 0.00512 corrigido
  (`reports/power_check.json`). Delta abaixo disso é "não distingue", não
  "não existe".

## Como rodar

```bash
.venv/bin/python src/predict.py          # gera submission.csv
.venv/bin/python src/predict.py --check  # valida o arquivo em disco
.venv/bin/python src/power_check.py      # MDE e curva de poder do desenho
```

Experimentos: `src/ablation.py`, `src/noise_probe.py`, `src/shift_check.py`,
`src/stack_probe.py`, `src/error_agreement.py`, `src/groupkfold_probe.py`,
`src/tabpfn_probe.py`, `src/tabicl_probe.py`, `src/surname_probe.py`,
`src/group_smooth_probe.py`, `src/seed_curve.py`. Cada um grava um JSON em
`reports/` com veredito gerado por código.

## Regra de publicação (permanente)

Todo aprendizado validado e toda ferramenta que funciona vão para o GitHub.
Lição sem commit não conta como aprendizado guardado.

```bash
./scripts/publish.sh "tipo: o que foi medido e qual o veredito"
```

O script roda o check da submissão, exige remote e `gh` autenticado, commita e
faz push. O que **não** é versionado: `data/` (dados da competição), `.venv/` e
`submission.csv` (derivado; o hash fica em `reports/submission.json`).

## Documentos

- `docs/DOSSIE-COMPETICAO.md` — base factual.
- `docs/LICOES.md` — lições validadas e erros já cometidos (nunca apagar).
- `AGENTS.md` — contrato do projeto.
- `reports/pesquisa-2026-12-12.md` — eixos de solução pesquisados.
- `reports/rodada-2026-12-12-resultados.md` — consolidado VERIFICADO/INFERIDO.
