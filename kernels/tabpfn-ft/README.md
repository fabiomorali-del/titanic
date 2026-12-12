# Kernel Kaggle: TabPFN v3.5 fine-tuned por dobra

O fine-tune do TabPFN v3.5 **nao cabe em 6 GB** (ver docs/LICOES.md #46), entao
o eixo D roda na GPU do Kaggle (T4 16 GB). Este diretorio e o pacote do kernel.

## Fonte canonica

- `kernel.py` — copia executavel do desenho de `src/tabpfn_finetune_probe.py`
  (mesmas features, mesmas dobras, mesmo teste pareado Nadeau-Bengio). A sonda
  local e a referencia do metodo; este arquivo so troca o device e o caminho
  dos dados.
- `features.py` — copia byte-a-byte de `src/features.py`, publicada como
  dataset privado porque o Kaggle nao monta imports locais (LICOES #50).
- `cv.py` — copia de `src/cv.py` (referencia; o kernel nao importa).

## Recursos necessarios (dataset_sources)

| slug | conteudo | por que |
|---|---|---|
| `fabiomorali/tabpfn-token-secret` | `token.txt` (53 B) | licenca Prior Labs; nunca no codigo |
| `fabiomorali/spaceship-features-module` | `features.py` | import do modulo |

Ambos privados. O token tambem pode vir por `TABPFN_TOKEN` no ambiente.

## Rodar

    cd kernels/tabpfn-ft
    kaggle kernels push -p .
    kaggle kernels status fabiomorali/spaceship-tabpfn-v35-finetune
    kaggle kernels output fabiomorali/spaceship-tabpfn-v35-finetune -p out/

## Saidas (/kaggle/working)

- `resultado.json` — mesmo shape de `reports/tabpfn_finetune_probe.json`
  (per_seed, paired_ft, paired_blend, mde, veredito).
- `oof.npz` — probs OOF por seed, permite reanalise sem refazer GPU.
- `submission.csv` — fit em todo o train com o braco vencedor.

## Armadilhas ja pagas

- `title` tem de slugificar igual ao `id` (LICOES #49a).
- `tabpfn==10.3` + sklearn 1.10: patch `is_pandas_df` antes do import (#47).
- Fallback de OOM: o kernel reduz `n_finetune_ctx_plus_query_samples`
  50k -> 16k -> 8k -> 4k em vez de perder a rodada.
- Sem token o kernel **nao falha**: roda so o braco CatBoost e marca
  `has_token: false`. Isso torna o pacote testavel em CPU.
