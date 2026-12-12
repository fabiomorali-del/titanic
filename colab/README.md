# Notebook Colab (alternativa quando a GPU do Kaggle esta ocupada)

## Arquivo

    colab/spaceship_tabpfn_finetune.ipynb

Gerado por `scripts/build_colab_nb.py` — nao editar o .ipynb a mao: edite
`src/features.py` ou o gerador e rode de novo. Isso mantem uma fonte unica
(o .ipynb embute `features.py` byte-a-byte, precisamente porque o repo nao
tem remote git e um `git clone` falharia no Colab).

## Como abrir

1. https://colab.research.google.com
2. File -> Upload notebook -> selecione este .ipynb
3. Runtime -> Change runtime type -> **GPU (T4)**
4. Icone de chave (Secrets) na barra esquerda -> adicione:
   - `TABPFN_TOKEN` = token do Prior Labs (obrigatorio para o braco B)
   - `KAGGLE_API_TOKEN` = opcional, so para baixar os CSVs automaticamente
5. Runtime -> Run all

Sem `KAGGLE_API_TOKEN`, a celula de dados pede upload de `train.csv` e
`test.csv` (Kaggle: Spaceship Titanic -> Data).

## O que ele mede

Mesmo desenho do probe local: 3 seeds x 5 dobras, CatBoost como referencia,
TabPFN v3.5 fine-tuned dentro da dobra (OOF honesto), teste pareado
Nadeau-Bengio e veredito contra o MDE pre-registrado de 0.005119.

Saidas: `/content/resultado_colab.json` e `/content/submission.csv`
(baixados automaticamente pela ultima celula).

## Custo esperado

Medido local: ~4,4 s/epoch com 2000 linhas, ~2,8 s apos warmup. Para o fold
inteiro com epochs=30 estimam-se **4-6 min por dobra**, ou **60-90 min** para
as 15 dobras. Dentro do limite do Colab, mas rode com a aba aberta.

## Armadilhas ja pagas (ver docs/LICOES.md)

- `TabPFNCUDAOutOfMemoryError` nao herda de `torch.cuda.OutOfMemoryError`
  (#54) — o `except` do notebook cobre as duas.
- `tabpfn` 10.3 quebra com sklearn 1.10 (#47) — a celula 4 injeta o shim.
- Nao subsamplear o treino: derruba a acc de 0.815 para 0.80/0.77 (#56).
