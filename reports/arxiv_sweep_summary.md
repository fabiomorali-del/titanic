# Pesquisa arXiv — Spaceship Titanic (2026-12-12)

Sweep da API arXiv + Semantic Scholar focado no estado atual da competicao.
Eixo aberto na hora da pesquisa: FT TabPFN v3.5 full-train (OOF honesto 0.8276,
5-fold; LICOES #82). IAS A/B/C ja convergiu: FT solo / seed-averaging e o alvo;
fusao FTXCat fechada.

Regra do repo: separar VERIFICADO (número lido/rodado) de INFERIDO (leitura de
abstract), com a linha literal que sustenta cada afirmacao.

## VERIFICADO (abstract lido na full text, nao o resumo da API)

- 2610.26794 (2026-10-19) "On Data Scaling in Tabular ML".
  LINHA LITERAL (abstract): "including such examples in context improves
  foundation-model performance, but does not prevent deterioration with
  increasing training size".
  → Confirmacao academica do risco do FT full-train: contexto maior melhora, mas
    nao garante monotonia. E a base da âncora honesta (LICOES #82/#83): o
    full-train pode regredir; o OOF 5-fold (cada linha fora do proprio contexto)
    e a âncora correta, nao um full-train pass.

- 2512.05469 (2025-12-05) "How Ensemble Learning Balances Accuracy and
  Overfitting: A Bias-Variance Perspective on Tabular Data".
  LINHA LITERAL: "tree based ensembles increase test accuracy by 5 to 7 points
  while keeping gaps below 3 percent" (em dados com estrutura nao-linear
  significativa; em dados quase-lineares o ensemble quase nao ajuda).
  → Endossa seed-averaging do FT (o movimento de vari com ganho realista que o
    IAS-B indicou). O FT e nao-linear; espera-se ganho com gap pequeno.

- 2608.17957 (2026-08-18) "Understanding the Surprising Generalization Properties
  of Tabular Foundation Models".
  LINHA LITERAL: "the strongest predictor of usefulness is the number of
  features rather than the number of instances" e "tabular in-context
  generalization is largely retrieval-based".
  → Coerente com LICOES #56 (subsample do contexto derruba a acc: 0.822->0.786
    no probe ft_ctx) e com o fechamento do eixo de 24 grupos de features.
    Nao reabre nada; apenas explica por que mais contexto de instancias nao
    salvou o subsample.

## INFERIDO (abstract curto via API; nao aprofundei — nao muda a decisao)

- 2406.01805 "TabMDA: In-context Subsetting" — aumento de contexto via
  subsetting/embedding. Aplicacao ao Titanic: possivel forma de aumentar o
  contexto do FT sem OOM, MAS o probe ft_ctx ja mostrou que subsample DERRUBA a
    acc (LICOES #56). Baixa prioridade: nao reabrir.
- 2607.13423 "Temperature Scaling Is Not Enough" — sobre calibracao com rotulos
  suaves. O nosso caso e rotulo binario limpo (nao soft-label), entao fora do
  escopo. O FT e o target de submissao e binario; calibracao nao e o gap.
- 6 citados pela IAS (2506.08982 FT-TFM, 2405.13396 FT-ICL, 2402.11137
  TuneTables, 2507.03971 Real-TabPFN, 2506.16791 TabArena, 2502.17361 Closer
  Look v2): todos ja estao no dossie e no LICOES; nenhum traz numero novo que
    mude a estrategia. Ajuste de FT com early stopping em fold (a receita do
    2405.13396) e exatamente o que o submit_only.py faz.

## Decisao da pesquisa (regra do repo: nunca inventar numero)

Nenhum achado abri eixo novo nem invalidou o atual. A estrategia continua:
  (1) FT TabPFN v3.5 full-train, 3-seed avg (âncora OOF honesta 0.8276);
  (2) seed-averaging em 5 seeds se houver apetite de vari (IAS-B);
  (3) fusao FTXCat segue FECHADA (abaixo do MDE, LICOES + IAS).
Proximo passo automatico: disparar o FT full-train no Colab (eixo 1 do
HEARTBEAT-FT) e submeter o resultado protegido pelo guardrail de provenance.

## Ruido descartado (ruins nao-tabular)

RATIC, RSNA-ICA, Fine-T2I, chest X-ray, PDE model reduction, ontologias,
CWE-detection: irrelevante. 42 hits topico, mas a maioria fora do dominio.
