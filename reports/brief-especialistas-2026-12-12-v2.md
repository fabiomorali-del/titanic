# Brief para especialistas — estado do Spaceship Titanic (2026-12-12, rodada 2)

Objetivo da mensagem: pedir sugestoes sobre onde procurar ganho, sabendo exatamente
o que ja foi refutado e qual e a resolucao do nosso instrumento de medida.

Tudo abaixo esta separado em VERIFICADO (saiu de execucao registrada em artefato)
e INFERIDO (interpretacao). Numeros sem fonte sao proibidos neste projeto.

---

## 1. Onde estamos

VERIFICADO
- Submissao congelada: ref 59729746, LB 0.80617 (anterior 59728767 = 0.80360,
  delta +0.00257). Restam 8 envios hoje.
- Artefato: submission.csv sha256 13c1698d4c0cbf63b93a716b3902f3ce7958724ac9abb89d4fe4e10a7e8d2e0e,
  4277 linhas, 2155 True / 2122 False.
- CV honesto (3 seeds x 5 folds, OOF): CatBoost single-seed medio 0.81541.
  Media de 5 seeds de probabilidade: +0.00353 pareado (3/3 seeds positivas,
  11/15 dobras positivas) -> expectativa 0.81894.
- Gap CV-LB = -0.01277. O SE de amostragem do LB e 0.00605 (n=4277), entao
  qualquer delta abaixo de ~0.012 no LB e indistinguivel de ruido.
- 1 linha do LB = 0.000234. O ganho de +0.00257 no envio = ~11 linhas.

## 2. O que ja foi fechado, e por que

VERIFICADO (cada item tem artefato em reports/)
- 24 grupos de features testados em ablation pareada 3x5. Nenhum passou.
  Maior delta observado: +0.00138 (SPEND_SPLIT).
- Celula G (HomePlanet=G, CabinNum 800-1200, Side=S): dentro +15/-23 = -8 acertos;
  fora 320/304/332 trocas contra 16/13/9 dentro; global -0.00146. Fechada.
- Threshold aninhado (tau por dobra): -0.00226, negativo em 3/3 seeds. tau=0.5 fica.
- Blend entre familias (CatBoost/LightGBM/logistica): -0.00299 por seed
  [-0.0, -0.00311, -0.00587]. Jaccard entre familias 0.5121-0.6774; oraculo das 3
  familias 0.8781. Ou seja: os erros sao diferentes, mas a escolha por linha nao
  se realiza em ganho real.
- GroupKFold vs Stratified 5-fold: -0.00046 medio, McNemar p 0.19/0.86/0.56.
- Regras deterministicas (Marte + Age<13; Europa + CryoSleep): +0.00019 global.
- Decodificador grupo-consistente: 1327 ambiguos, so 90 em grupo confiante,
  maioria acertaria 40 (44%) -> refutado.
- Quase-duplicados com rotulo conflitante: 17/79 = 0.2152, CP95 [0.1306, 0.3220].
- Dependencia intra-grupo: 0.5545 vs permutacao 0.5005 [0.4861, 0.5173],
  excesso +0.0541, p<0.005 (4501 pares). Existe, e as features ja a carregam.
- Shift treino/teste: adversarial AUC 0.5428 [0.5325, 0.5536]; todo o sinal no
  bloco cabin (AUC 0.6231); nenhuma marginal passa Holm; celula G chi2 p=0.749.
  Veredito: diferenca detectavel, porem pequena.

## 3. O ponto que muda a leitura de tudo: o instrumento e cego

VERIFICADO
- SE pareado mediano das 14 ablacoes: 0.00122; MDE80 = 0.00341 (desenho 3x5,
  teste ingenuo por linha).

INFERIDO (aplicacao direta da correcao de Nadeau & Bengio, 2003)
- Com reamostragem de CV, o teste ingenuo subestima o SE. Fator de inflacao
  sqrt(1 + k*n_te/n_tr) = 1.50 com k=5, n_te/n_tr = 1739/6954 = 0.25.
- MDE80 corrigido: 0.00512 (visao de uma repeticao) ou 0.00744 (tres repeticoes).
- Maximo esperado de 14 nulos (reports/power_check.json): +0.00202 no ponto de
  50% e +0.00262 no ponto de 80% (visao ingenua); com a correcao,
  +0.00304 e +0.00393.
- Maior delta observado: +0.00138. Conclusao: os 24 "sai" significam
  "o desenho nao distingue de zero", nao "o efeito e zero".
- Para resolver MDE 0.002 sao 44 unidades pareadas (~9 seeds x 5 folds).

Consequencia pratica: com o instrumento atual, so um efeito >= ~0.005 e
detectavel com 80% de poder. Qualquer proposta de +0.002 e indistinguivel de
ruido por construcao.

## 4. Evidencia externa nova (pesquisada hoje)

VERIFICADO (via API do Kaggle, notebooks publicos baixados e lidos)
- Topo publico desta competicao agora e TabPFN v3.5 fine-tuned dentro de cada
  dobra, com stacking aninhado e CV group-aware. O autor declara CV 0.82020 e
  LB 0.82604 com 12 envios (notebook taeyangg4/2026-tabular-foundation-models-no-leak-no-cheat).
- Um notebook de replay (prvsiyan/...group-graphs-honest-cv) reporta CV aninhado
  0.831128 para esse stack -- MAS ele reusa probabilidades OOF do autor original,
  geradas com outras dobras. Isso e vazamento por construcao: as OOF alheias
  foram produzidas por modelos que viram as linhas que o replay valida. O numero
  nao e comparavel ao nosso e nao deve ser perseguido.
- O notebook "0.82137 Solution" (bsthere) e sonda de LB, nao metodo: tem
  use_best_public_override=True, best_public_target_score=0.82137 e sobrepoe as
  predicoes com bits do alvo. Descartado.

INFERIDO
- TabPFN e a unica familia publicamente demonstrada como ortogonal ao GBDT aqui.
  Mecanismo plausivel: prior sobre funcoes tabulares aprendido em milhoes de
  datasets sinteticos, sem particao recursiva -- logo, sem o vies de borda em
  escada e sem a variancia de folha pequena. Se for verdade, o Jaccard com o
  CatBoost deve cair para ~0.6 e o blend deve pagar.

## 5. Perguntas objetivas para voces

1) Dado MDE corrigido de 0.0051, qual e o minimo de evidencia que voces aceitariam
   para promover uma mudanca de modelo? Voces concordam que o criterio deve ser
   delta pareado + IC corrigido, e nao acuracia de um run isolado?

2) TabPFN (v2/v3.5) fine-tuned por dobra: qual mecanismo preve ganho aqui, e qual
   assinatura OOF refutaria a previsao? Proposta de teste: mesma malha 3x5 pareada,
   Jaccard vs CatBoost, blend aninhado. Se Jaccard > 0.75 e delta < 0.002, e a
   mesma coisa de novo (foi o que LightGBM fez).

3) Surname/familia como feature (presente nos notebooks publicos, ausente nas
   nossas 16 colunas): mecanismo = unidade familiar compartilha destino acima do
   que cabine/grupo explicam. Teste honesto = target encoding dentro da dobra,
   folds agrupados por Surname. Custo ~20 min. Vale entrar na fila?

4) Existe algum caminho para >= +0.005 sem feature nova? Se sim, explicitem o
   teste que o distingue de ruido dado MDE 0.0051. Se a resposta for "nao",
   digam isso explicitamente: congelar tambem e uma decisao defensavel.

## 6. O que nao precisamos ouvir de novo

- "Teste XGBoost/LightGBM para diversidade": mesmo vies indutivo, ja medido,
  Jaccard alto, blend nulo.
- "Ajuste o threshold": ja refutado com tau aninhado (3/3 seeds negativo).
- "Pseudo-label no teste": razao rotulado:nao-rotulado = 2:1, ganho esperado
  abaixo do MDE, e o teste muda a distribuicao (shift de cabin).
- "Use LB para escolher": o LB desta competicao e calculado sobre todo o teste;
  cada envio e uma consulta ao gabarito e 8 restam.

## 7. Atualizacao — o que ja foi medido depois desta versao

Nao respondam as perguntas 3 e 4 como se estivessem abertas; as duas foram
fechadas por medicao em 12/12, com teste pareado de 15 unidades:

1) **Sobrenome como identidade familiar** (`src/surname_probe.py`): delta por
   seed +0.00046 / +0.00092 / -0.00161; pareado -0.00008, IC95 corrigido
   [-0.00528, +0.00513], p=0.977. Nulo. Cabine, grupo e posicao ja codificam a
   familia, e o CatBoost ja aplica estatistica de alvo ordenada nas categoricas.
2) **TabICLv2** (modelo de fundacao aberto, INRIA; ELO 1565 no TabArena contra
   1394 do CatBoost tunado): sozinho -0.00698, IC [-0.02117, +0.00721]; blend
   50/50 +0.00050, IC [-0.00840, +0.00940]. Nulo. O smoke de uma dobra dava
   +0.00748 — a licao e que uma dobra nao mede nada.
3) **Suavizacao intra-grupo** (usar os +5.4pp de coerencia intra-grupo ja
   medidos): lambda 0.5 -> -0.00169, IC [-0.00538, +0.00201]; lambda 1.0
   derruba para 0.760. A coerencia ja esta dentro das features.
4) **Mais seeds**: 5 e o ponto de parada. Correlacao media entre seeds 0.9841;
   15 vs 5 = -0.00150, IC [-0.00589, +0.00290].

Portanto a pergunta 4 agora e mais estreita, e vale so para ela a resposta:
existe caminho para >= +0.005 **sem feature nova**? O unico eixo com evidencia
externa que sobrou e TabPFN-3.5 com fine-tuning por dobra (o notebook publico
honesto chega a CV 0.82020 fazendo isso), que exige aceite de licenca e token
da Prior Labs. Fora disso, a resposta defensavel e congelar.

Evidencia externa sobre o instrumento: discussao Kaggle 712563 relata o mesmo
codigo rodado 8 vezes com notas de 0.80230 a 0.82069 neste LB. O LB nao
distingue modelos separados por menos de ~0.01; ele confirma, nao decide.
