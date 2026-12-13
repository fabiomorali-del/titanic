# HEARTBEAT-FT — loop autonomo IAS + Laya (30 min)
# Mantido em disco para sobreviver a compactacao/restart. Leia no inicio de cada tick.

## Ordem do usuario (2026-12-12, 100% automatico, nao perguntar)
"consulte a comissao de IAS para lhe ajudar, inclusive use os modelos disponiveis nos
endpoints cadastrados no hermes e pergunte a eles a cada 30 min solucoes, troque ideias,
teorizem, procure paper, formulas e tudo mais que possa utilizar, nao me pergunte nada,
crie um heartbeat para que minitore e nao te deixe ocioso, decida com laya, nao me
pergunte nada 100% no automatico."

## Estado atual (atualize a cada tick) — tick 2026-12-12 21:0x -03
- **[FEITO] FT full-train SUBMETIDO.** Run 20261212-204702-2eaa80 completou (3 fits
  full-train seeds 42/7/2024, ctx=50000 cada, GPU). OUT completo:
  `submission.csv` (4277 linhas, pos=0.5336), `oof.npz` (48 KB, provenance),
  `test_prob.npy`, `final.json` (tag tabpfn35-ft-avg-4272024, mean_prob 0.50894).
- **GUARDRAIL LIBEROU** (dry-run antes do --go, gate exato do contrato):
  `"oof_acc": 0.82756`, `"floor": 0.79`, `"ok": true`, `"paired": true`;
  sinal `"std": 0.3672`, `"ok": true`. Sem `--allow-*`.
- **LB: 0.82137** (ref 59778998, status COMPLETE, verificado por
  `kaggle competitions submission 59778998`). Gap OOF→LB = **0.00619** (bem menor
  que a banda 2.01pp assumida). FT bate CatBoost 5-seed (0.80617) por **+0.01520**
  e CatBoost s42 (0.80523) por +0.01614. Melhor LB do projeto ate agora.
- **CUSTO INESPERADO: 2 slots para 1 predicao.** Ha uma submissao IRMA
  #59778960, 30s ANTES da minha, com descricao diferente
  ("TabPFN v3.5 FT 3-seed avg full-train (oof 0.82756)") e **mesmo score 0.82137**.
  Um subagente/cron IRMAO rodava o mesmo job no mesmo repo (o runtime registrou
  "modified by sibling subagent 20261212_210101_10c97ed1") e submeteu o mesmo
  arquivo em paralelo. Slots hoje: 2 usados, 8 restantes (reseta 00:00 UTC).
  Ver LICOES #85/#86.
- **[FEITO] Dedup por conteudo no submit_csv.py** (fecha o buraco acima): sha256 do
  arquivo comparado com o `<ref>.raw` que o Kaggle devolve para cada submissao
  existente + ledger local `reports/submitted_hashes.json` + `flock` em volta do
  envio (re-checa o hash ja com o lock na mao). TESTADO contra caso positivo real:
  `"already_on_kaggle": "59778960", "checked": 4` →
  `JA SUBMETIDO ... Nada enviado (cota preservada)`.
- PENDENTE/ABERTO: eixo de ganho real esgotado — 5-seed FT (+0.002 a +0.006 OOF
  estimado) e o unico movimento restante e custa ~8 fits de 30 epocas no Colab
  para ~+0.2-0.6pp. O gap OOF→LB medido (0.62pp) torna esse ganho DETECTAVEL,
  entao vale a pena — decidir com Laya.

## Historico (anterior)
- Melhor predicao VALIDA antes deste tick: CatBoost 5-seed LB 0.80617.
  - FT run 170055 deu so OOF (0.8276), sem submission.csv; run 165507 era CatBoost.
  - outputs/tabpfn_ft_s42_f0f1_test.csv: INVALIDA (cheat/coin-flip 0.523).
- ÂNCORA HONESTA (LICOES #82): FT 0.8263/0.8247/0.8257 (5-fold OOF) so e valido porque
  cada fold e previsto FORA do proprio contexto. Full-train (val no contexto) daria
  0.8798 = VAZADO; subsample do contexto derruba para 0.786 (#56). O oof.npz do 170055
  e o oof honesto que o guardrail pareia por diretorio.
- IAS A/B/C convergido (2026-12-12): FT solo / seed-averaging e o alvo; FUSAO FTxCat
  FECHADA. Seed-averaging do FT e o unico movimento de vari com ganho realista.
  **Confirmado em LB:** FT solo ja supera CatBoost em 1.52pp — a fusao nao e
  necessaria para ganhar.

## Eixos fechados (nao reabrir sem a transformacao exata)
- 24 grupos de features: max|delta| 0.00188, todos testados (sai/inconclusivo).
- TFM: TabICL -0.00698, Mitra -0.02052 (p=0.002), TabPFN zero-shot 0.505 (moeda).
- GroupKFold vazamento: -0.00046 (limpo).
- CatBoost 5-seed: LB 0.80617 (submetido). 10-seed ~0.82 (rendimento decrescente).
- CatBoost s42 single: LB 0.80523 (submit-teste #59776717) — regrediu 0.00094 vs 5-seed.
- FUSAO FT x Cat (LICOES + IAS): fechada, abaixo do MDE.

## Acoes disponiveis (Laya decide a cada tick)
1. ~~SUBMIT_FT~~ **FEITO 2026-12-12 21:07 -03 → LB 0.82137** (ref 59778998). Não repetir.
2. SEED_AVG_5: seed-averaging do FT em 5 seeds (o IAS-B endossa; vari com ganho). Requer
   rodar 5 seeds no Colab (3+ ainda faltam s1, s2 extra) — mais caro, ganho +0.002 a +0.006.
3. IAS_DEEPER: re-perguntar a comissao (modelo rotativo) sobre o gap OOF 0.8276 vs LB.
4. PAPER: formula/paper de ensemble TFM+GBDT aplicavel (TabArena PHE, TabForestPFN FT).
5. AGUARDAR: sem eixo com ganho > MDE aberto nao gastar slot; registrar e pausar.

## Log de ticks (mais recente primeiro)
- (tick) 2026-12-12 ~21:13 -03 — **dedup de submissao consertado e provado.**
  O dedup por hash (LICOES #85) estava inoperante: `checked: 0` em toda validacao.
  Causa: `submission-download` no CLI 2.2.5 assina `<id> -p <dir>` (sem competicao,
  sem `-s`) e grava `<ref>.raw`, nao `submission.csv` — cada download falhava em
  silencio e o contador ficava em zero. Round-trip VERIFICADO:
  `sha256sum 59778998.raw` = `53fcb34e…a552` = hash do nosso `submission.csv`.
  Depois do fix, mesmo arquivo: `"already_on_kaggle": "59778960", "checked": 4` →
  `JA SUBMETIDO ... Nada enviado (cota preservada)`. LICOES #86.
- (tick) 2026-12-12 ~21:08 -03 — **FT SUBMETIDO, LB 0.82137 (novo recorde do projeto)**.
  Fluxo exato: OUT do run 20261212-204702-2eaa80 conferido completo (4 arquivos) →
  dry-run `submit_csv.py` sem `--go` → `paired=true`, `oof_acc=0.82756`, `std=0.3672`
  → `--go` → ref 59778998 COMPLETE 0.82137. Guardrail liberou sem nenhum `--allow-*`.
  Gap OOF→LB medido pela primeira vez para o FT: **0.00619** (não os 2.01pp que a banda
  do CatBoost fazia supor). Duas submissões irmãs do mesmo arquivo (59778960 e 59778998,
  30s de diferença, mesmo score) → 2 slots para 1 predição; falta lock. LICOES #84/#85.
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
