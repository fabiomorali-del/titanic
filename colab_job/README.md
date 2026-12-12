# Job do Colab (plugin hermes-colab)

`job.py` roda o eixo D do projeto: TabPFN v3.5 fine-tuned por dobra, 3 seeds x
5 folds, OOF honesto, teste pareado Nadeau-Bengio contra o MDE de 0.005119.

Instalado para rodar via `colab_run` do plugin `hermes-colab` (T4, auto-resume).

## Por que existe

A GPU local (RTX 3050, 6 GB) nao cabe o fold inteiro: o fit estoura em
`TabPFNCUDAOutOfMemoryError` e subsamplear derruba a acuracia (LICOES #56).
A cota batch da GPU do Kaggle esta presa em sessoes interativas (LICOES #51).
O Colab e o caminho que nao depende de clique humano nem da cota do Kaggle.

## Contrato de saida

Em `$HERMES_COLAB_OUTPUT_DIR`:

    state.json      progresso por dobra -> retoma em vez de reiniciar
    oof.npz         probabilidades OOF (cat_<seed>, ft_<seed>, y)
    resultado.json  per_seed + pareado + veredito
    submission.csv  PassengerId, Transported

`HERMES_PROGRESS {"step":n,"total":15,"label":...}` no stdout para o plugin.

## Fallback de contexto

O fit tenta `n_finetune_ctx_plus_query_samples` em (50000, 16384, 8192, 4096) e
cai para o proximo em OOM. Medido localmente: piso do modelo ~4.07 GiB.
