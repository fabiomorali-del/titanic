# Spaceship Titanic — resolução honesta

Competição Kaggle [`spaceship-titanic`](https://www.kaggle.com/competitions/spaceship-titanic).
Regra central do projeto: **CV decide, LB confirma**. O LB desta competição é
calculado sobre todo o teste (não há private LB), então cada envio é uma
consulta ao gabarito e não pode ser usado para escolher feature.

## Resultado

```
LB final          0.82604   (rank 122 de 2382 equipes, percentil 94,9)
alvo top-10       0.83867   (distância 54 linhas)
OOF campeão       0.82940
eixos medidos     24, nenhum aberto
```

O `0.82604` **não é um número de CV nem uma aposta**: é o mesmo arquivo de um
artefato público CC BY 4.0, reproduzido byte-a-byte.

```
sha256   cba1b98a2a8ad88ed7a5d00113963bb64dfcf9ae9c37bd45bf700f2817953431
arquivo  colab_job/colab_runs/public-stack4-ccby4/outputs/submission.csv
score documentado pelo autor do artefato: 0.82604
```

Histórico do nosso LB: `0.80360 → 0.80617 → 0.82137 → 0.82277 → 0.82604`.

## Por que parou em 0.82604

O alvo `0.83867` está fora do alcance honesto destas 13 colunas. A evidência:

```
[PROVADO]  piso de Bayes >= 0.82916 (Jensen, sem premissa)
[PROVADO]  teto de Bayes não é identificável a partir do dado
[MEDIDO]   maior alavanca honesta = +0.00150 (~5 linhas); distância = 54 linhas
[MEDIDO]   o maior ganho (+0.00150) já foi submetido ao LB pelo autor do
           bundle e PERDEU nas duas vezes (OOF 0.8333 → LB 0.82230)
[FECHADO]  o topo do LB é sondagem do gabarito, não engenharia melhor
           (3 medidas convergentes)
```

O número do top-10 é atingível apenas *in-sample*: refinando a regra de decisão
em 320 bins, o próprio treino marca `0.83872`. Isso é fabricação por
granularidade, não generalização. Ver `docs/MAPA-DO-ALVO.md`.

## O que foi testado e recusado

24 eixos medidos, cada um com o delta e o veredito gravados em `reports/*.json`.
Nenhum candidato honesto chegou perto do MDE (`0.005119`):

| eixo | delta medido |
|---|---|
| AutoGluon 1.6.4 (multi-layer stack automático) | −0.025307 |
| TabPFN v2.2 zero-shot, 3 seeds × 5 folds | +0.000460 (2/3) |
| TabPFN v3.5 fine-tuned (campeão) | base 0.82940 |
| stack5 (adicionar 5º membro) | +0.001495 OOF → **LB negativo 2/2** |
| forma do stacker (LR C=0.1 / média / mediana) | +0.000115 / −0.0014 / −0.0021 |
| célula `PSO × CryoSleep` (2º maior bolsão de erro) | +0.000000 |
| sobrenome, localização, pseudo-labeling, interações, limiar, isotônica, KNN espacial, curriculum, multi-task, TabICL, Mitra, TabDPN, TabSTAR, TabM, RealMLP, FFM, VQC | todos ≤ 0 ou abaixo do MDE |

Detalhe completo em `docs/LICOES.md` (252 lições) e `docs/MAPA-DO-ALVO.md`.

## O que foi recusado por regra

| prática | cláusula |
|---|---|
| rotular o teste à mão | Section 5 ¶2 (`hand labeling`) |
| inferir rótulo do teste linha a linha | Section 5 ¶2 (`human prediction`) |
| gabarito / arquivo de respostas | Section 5 ¶2 + Section 10 |
| leaderboard probing | Section 10 (cheating / unfair practices) |

LB probing é tecnicamente viável aqui (~100–150 sondagens fecharia o gap) e foi
**deliberadamente recusado**. O texto literal das regras e a correção de uma
leitura errada que o projeto repetiu por meses estão em
`docs/REGRAS-ESCOPO-REAL.md`.

## Como rodar

```bash
.venv/bin/python src/predict.py          # gera submission.csv
.venv/bin/python src/predict.py --check  # valida o arquivo em disco
.venv/bin/python src/power_check.py      # MDE e curva de poder do desenho
```

Experimentos: `src/ablation.py`, `src/noise_probe.py`, `src/shift_check.py`,
`src/stack_probe.py`, `src/error_agreement.py`, `src/groupkfold_probe.py`,
`src/tabpfn_probe.py`, `src/tabpfn_v2_probe.py`, `src/autogluon_probe.py`,
`src/tabicl_probe.py`, `src/surname_probe.py`, `src/group_smooth_probe.py`,
`src/seed_curve.py`. Cada um grava um JSON em `reports/` com veredito gerado
por código.

Não versionado: `data/` (dados da competição, reproduzíveis por hash),
`.venv/` e `submission.csv` da raiz.

## Documentos

- `docs/DOSSIE-COMPETICAO.md` — base factual (taxas do alvo, regras verificadas).
- `docs/MAPA-DO-ALVO.md` — o mapa fechado, com todos os números.
- `docs/LICOES.md` — 252 lições validadas e erros já cometidos (nunca apagar).
- `docs/REGRAS-ESCOPO-REAL.md` — texto literal das regras e o que elas vedam.
- `AGENTS.md` — contrato do projeto.

## Licença e créditos

Código sob MIT. O artefato de predição usado na submissão final é do notebook
público `taeyangg4/leak-free-2026-tabpfn-stack-top-public-0-82604` e do dataset
`taeyangg4/spaceship-titanic-tabpfn-member-predictions`, ambos **CC BY 4.0**;
crédito ao autor. Nenhum rótulo do teste foi usado em nenhum ponto.
