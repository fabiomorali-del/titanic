# Submissao 1 — 2026-12-12

## Resultado

| campo | valor |
|---|---|
| ref | 59728767 |
| arquivo | `submission.csv` |
| data | 2026-12-12 02:31:41 |
| status | COMPLETE |
| **LB score** | **0.80360** |
| **CV prevista** | **0.81541** (CatBoost, 3 seeds x 5 folds) |
| **gap** | **-0.01181** (LB abaixo da CV) |

sha256 do arquivo: `0446c850e8e71b598a3b5f8ce5f6f694c76cb3b6b95ee21529a31b4332ebb889`

## O que gerou

`src/predict.py`, sem pos-processamento nem feature extra:

- features: `BASELINE_GROUPS` de `src/features.py` (16 colunas: HomePlanet,
  CryoSleep, Deck, Destination, Age, VIP, Side, 5x log1p gasto, TotalLog,
  CabNum, CabinCount, Pos)
- modelo: CatBoost, `iterations=600, lr=0.05, depth=6, l2_leaf_reg=3.0`, seed 42
- limiar: `tau = 0.5`
- taxa de True na submissao: 0.5106 (train = 0.5036)

## Validacao local (aceite da FASE 6), 8/8 OK

```
[OK] colunas == ['PassengerId','Transported']
[OK] 4277 linhas
[OK] PassengerId 1:1 com sample_submission (4277 ids unicos)
[OK] PassengerId 1:1 com test.csv
[OK] ordem dos ids preservada
[OK] valores so 'True'/'False' (string)
[OK] taxa de True em 0.45..0.56: 0.5106
[OK] sem nulos
```

## Leitura do gap

`LB 0.80360` contra `CV 0.81541` = **-1.18 ponto**. Duas explicacoes possiveis, e
este submissao **nao** separa as duas:

1. **Ruido de tamanho amostral.** 4277 linhas, `p=0.5`: o erro padrao de uma
   acuracia nesse tamanho e `sqrt(0.5*0.5/4277) = 0.0076`, ou 0.76 ponto. Um gap
   de 1.18 ponto e ~1.5 erro padrao, ou seja **bem dentro do esperado**.
2. **A CV ser otimista.** O CV foi medido nas mesmas 8693 linhas de train, e o
   test vem de uma populacao possivelmente um pouco diferente. Mas aqui nao ha
   vazamento de grupo (intersecao train/test = 0 grupos), entao a diferenca nao
   teria essa causa.

Conclusao honesta: **com uma submissao e 1.18 ponto de gap, nao se distingue
ruido de viés.** Precisaria de mais submissoes com modelos genuinamente
diferentes para ver se o gap persiste.

ATENCAO — o LB desta competicao e calculado sobre TODO o test (nao ha private
LB). Cada submissao e uma consulta ao gabarito. Nao usar o LB para escolher
feature: a regra do repo (CV decide, LB confirma) vale aqui mais do que nunca.

## Registro

- Restam 9 submissoes hoje (limite 10/dia).
- A conta estava desbloqueada nesta data: `kaggle competitions submissions`
  responde a tabela em vez de 403. FASE 0 concluida.
