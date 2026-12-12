# HEARTBEAT-FT — loop autonomo IAS + Laya (30 min)
# Mantido em disco para sobreviver a compactacao/restart. Leia no inicio de cada tick.

## Ordem do usuario (2026-12-12, 100% automatico, nao perguntar)
"consulte a comissao de IAS para lhe ajudar, inclusive use os modelos disponiveis nos
endpoints cadastrados no hermes e pergunte a eles a cada 30 min solucoes, troque ideias,
teorizem, procure paper, formulas e tudo mais que possa utilizar, nao me pergunte nada,
crie um heartbeat para que minitore e nao te deixe ocioso, decida com laya, nao me
pergunte nada 100% no automatico."

## Estado atual (atualize a cada tick)
- Melhor predicao submissovel VALIDA em disco:
  - FT standalone (Colab full-train): AINDA NAO gerada. O run 170055 deu so OOF (0.8276),
    nao escreveu submission.csv. O run 165507 escreveu submission.csv MAS de CatBoost
    (tag catboost-s42, has_token=false) — nao e FT.
  - outputs/tabpfn_ft_s42_f0f1_test.csv: INVALIDA (cheat/coin-flip 0.523, nao submeter).
  - Colab pronto (OAuth ok, 0 runtimes). **6/10 slots hoje** (2 queimados: submit-teste
    #59776717 CatBoost s42 LB 0.80523, e o teste de integracao do guardrail com --go).
- EIXO ABERTO: gerar FT full-train (Colab GPU >=16GB) → predicao de test VALIDA
  (âncora honesta 0.8276) → submeter. Guardrail de submit_csv.py PRONTO e testado SEM
  --go (caso-ruim f0f1 bloq., caso-bom OUT pareado libera).
- ÂNCORA HONESTA (LICOES #82): FT 0.8263/0.8247/0.8257 (5-fold OOF) so e valido porque
  cada fold e previsto FORA do proprio contexto. Full-train (val no contexto) daria
  0.8798 = VAZADO; subsample do contexto derruba para 0.786 (#56). O oof.npz do 170055
  e o oof honesto que o guardrail pareia por diretorio.
- IAS A/B/C convergido (2026-12-12): FT solo / seed-averaging e o alvo; FUSAO FTxCat
  FECHADA (blend w=1.0 e argmax; ganho de qualquer fusao <=0.3pp < banda de erro
  OOF->LB de 2.01pp; oraculo 0.857 nao e extrair). Seed-averaging do FT e o unico
  movimento de vari com ganho realista.

## Eixos fechados (nao reabrir sem a transformacao exata)
- 24 grupos de features: max|delta| 0.00188, todos testados (sai/inconclusivo).
- TFM: TabICL -0.00698, Mitra -0.02052 (p=0.002), TabPFN zero-shot 0.505 (moeda).
- GroupKFold vazamento: -0.00046 (limpo).
- CatBoost 5-seed: LB 0.80617 (submetido). 10-seed ~0.82 (rendimento decrescente).
- CatBoost s42 single: LB 0.80523 (submit-teste #59776717) — regrediu 0.00094 vs 5-seed.
- FUSAO FT x Cat (LICOES + IAS): fechada, abaixo do MDE.

## Acoes disponiveis (Laya decide a cada tick)
1. SUBMIT_FT: correr submit_only.py no Colab (3-seed avg full-train FT, escreve oof.npz
   + submission.csv no MESMO OUT → guardrail libera por provenance). 1 slot. OOF 0.8276,
   LB esperado ~0.818-0.824. Risco: overfit leve do full-train + gap OOF->LB ~2pp.
2. SEED_AVG_5: seed-averaging do FT em 5 seeds (o IAS-B endossa; vari com ganho). Requer
   rodar 5 seeds no Colab (3+ ainda faltam s1, s2 extra) — mais caro, ganho +0.002 a +0.006.
3. IAS_DEEPER: re-perguntar a comissao (modelo rotativo) sobre o gap OOF 0.8276 vs LB.
4. PAPER: formula/paper de ensemble TFM+GBDT aplicavel (TabArena PHE, TabForestPFN FT).
5. AGUARDAR: sem eixo com ganho > MDE aberto nao gastar slot; registrar e pausar.

## Log de ticks (mais recente primeiro)
- (tick N) 2026-12-12 ~00:45 — pesquisa arXiv (sweep API + Semantic Scholar, 48 hits):
  3 achados NOVOS validam o eixo, nenhum abre/fecha nada: (1) 2610.26794 Data
  Scaling TFM — "contexto maior melhora mas nao impede a piora com training size"
  (base do risco do FT full-train, LICOES #82/#83); (2) 2512.05469 Ensemble
  bias-variance tabular — endossa seed-averaging; (3) 2608.17957 generalizacao
  retrieval-based TFM — preditor mais forte e nº de FEATURES nao instancias
  (coerente com LICOES #56 e fechamento do eixo de features). Relatorio completo
  em reports/arxiv_sweep_summary.md (VERIFICADO x INFERIDO).
- (tick N+1) 2026-12-12 ~00:50 — SUBMIT_FT disparado: run Colab
  20261212-204702-2eaa80 (T4, submit_only.py, 3 fits full-train seeds 42/7/2024 +
  media de probs + submission.csv + oof.npz no MESMO OUT = provenance). ~25 min.
  O guardrail de submit_csv.py so libera --go quando o oof.npz do run estiver ao
  lado da submission (caso-bom). Apos concluir: checar colab_status, validar o
  OUT com submit_csv.py (dry-run sem --go primeiro), depois --go (1 slot; restam 6).
- (tick N) 2026-12-12 ~00:30 — consolidacao: probe ft_ctx (0.82289 fold-train honesto /
  0.87982 full-train vazado / 0.78608 subsample) + IAS B/C (FT solo/seed-avg, fusao
  fechada). LICOES #82 e #83. Guardrail de provenance testado sem --go. Slots 6.
- (tick 0) 2026-12-12 ~21:40 — setup: comissao IAS disparada (A/B/C em modelos rotativos
  free), Laya disponivel (laya_venv), Colab pronto, 8 slots, FT full-train nao gerada.
