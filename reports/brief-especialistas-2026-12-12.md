# Brief para especialistas — Spaceship Titanic, 2026-12-12

Nosso problema nao e "achar feature". E decidir se ainda existe sinal alcancavel.
Tudo abaixo e medido neste repo; numero sem fonte aqui nao entra.

## 1. Estado medido (linha de saida literal)

Melhor modelo: CatBoost (`iterations=600, lr=0.05, depth=6, l2_leaf_reg=3.0`,
16 features de `BASELINE_GROUPS`, tau=0.5)
  CV = 0.81541  (3 seeds x 5 folds, 8693 linhas, OOF)
  desvio entre seeds = 0.00649

Submissao 1 (ref 59728767): LB = 0.80360. Gap = -0.01181.
Nesta competicao o LB e calculado sobre TODO o teste (nao existe private LB):
cada submissao e uma consulta ao gabarito. Logo o LB nao decide nada; a CV decide.

## 2. Ja fechado por medicao — nao sugerir de novo

- 24 grupos de features testados em ablation pareada 3 seeds x 5 folds: todos nulos.
- Celula G x CNum 800-1200 x Side S (a "descoberta" mais forte do EDA):
    como feature direta: delta -0.00192 (p=0.078)
    como feature aninhada: delta -0.00169 (p=0.223)
    diagnostico interno OOF: acuracia DENTRO da celula 0.92203 -> 0.91423
    transicoes dentro da celula: ganhos +15, perdas -23, liquido -8 acertos
    delta global medio: -0.00146
  Leitura: o GBDT ja representava a celula; a binaria e redundante.
- Limiar por validacao aninhada (tau escolhido no inner fold):
    delta -0.00226, negativo nas 3 seeds (-0.00196, -0.00138, -0.00345). tau=0.5 fica.
- Forcar a celula para 1 como pos-processamento: -6.14 pontos de acuracia.
- Regras deterministicas reais (Mars + Age<13 = 100% transportado, 174 casos;
  Europa + CryoSleep = 98.9%, 911 casos) cobrem 12.5% do train. Sao sanity check;
  ainda nao medimos se o modelo ja acerta esses casos (auditoria pendente).
- Imputacao sofisticada, total de gasto substituindo as 5 colunas, genero por
  nome, tamanho de familia por sobrenome: publicamente negativos.

## 3. O que a submissao diz e o que ela nao diz

|gap| = 1.18 ponto. Erro padrao de uma acuracia em 4277 linhas: 0.006 a 0.008,
dependendo do p usado. Ou seja 1.5 a 2.0 erros padrao. Com UMA submissao nao se
distingue ruido amostral de CV otimista. Nao vou perseguir esse gap com
submissoes: seria sondar o gabarito, e 10/dia por 2 meses e literalmente o metodo
de quem esta no topo do LB.

Referencia externa: teto honesto 0.80-0.82 (consenso do forum + nosso baseline).
Teto nao e limite de Bayes — e o que se sustenta sem vazamento.

## 4. A pergunta grande desta rodada

**Que fracao do erro restante (~18.5%, ~1610 de 8693 casos OOF) e ruido de rotulo
compartilhado por qualquer modelo, e que fracao e sinal que uma familia de modelo
diferente captura e o CatBoost nao?**

Por que essa e a pergunta e nao outra: feature ja deu 24 nulos; a proxima alavanca
nao testada e diversidade de modelo, e ela so vale se os erros forem diferentes.
A pergunta tem resposta binaria e operacional, nao opinativa.

## 5. Desenho do teste (o que eu vou rodar aqui)

Tres familias no MESMO esquema 3 seeds x 5 folds OOF, mesmas features:
  1. CatBoost (referencia)
  2. LightGBM (ou XGBoost, uma so, escolhida por CV)
  3. Regressao logistica regularizada com one-hot + splines em log-gasto

Medir:
  (a) acuracia OOF individual de cada familia;
  (b) Jaccard dos conjuntos de erro: |erro_A ∩ erro_B| / |erro_A ∪ erro_B|;
  (c) delta pareado do blend (media de probabilidades) contra CatBoost puro.

Criterio pre-registrado (decidido ANTES de ver o numero):
  - entra se delta pareado >= +0.002 e positivo em 3/3 seeds;
  - para se Jaccard de erro > 0.85 entre familias: o erro e o mesmo, nao ha o que
    colher, e o teto de ~0.816 e operacionalmente o fim;
  - qualquer coisa entre os dois: reportar como inconclusivo, nao como ganho.

## 6. O que eu preciso de voce (respostas concretas, nao listas de ideias)

1. Qual familia ou mecanismo voce aposta que erra DIFERENTE do CatBoost neste
   dataset, e por que? Nomeie o mecanismo (ex.: fronteira linear em log-gasto,
   interacao de alta ordem que o depth=6 nao alcanca). "Tente XGBoost" nao serve.
2. Sem feature nova, qual o seu caminho para >= +0.003 de CV? Com mecanismo e
   com o teste que o refutaria.
3. Voce acha que ~0.815 e ruido de rotulo? Como estimaria a fracao de erro
   irredutivel usando SO o train, sem tocar no LB?
4. O que te faria declarar "pare" neste problema? Quero um criterio, nao um desejo.
5. Voce ve razao para o test diferir do train? Medimos: 0 grupos de viagem em
   comum entre train e test, missing ~2-2.5% em ambos.

## 7. Regras que valem para qualquer proposta

- Progresso se mede em CV OOF, 3 seeds, teste pareado. Nunca em LB.
- Feature nova so entra com delta pareado >= +0.002 e positivo nas 3 seeds.
- Toda premissa de regra/pos-processamento vira contagem de violacoes antes de
  entrar na cadeia.
- Report separa VERIFICADO (com linha de saida) de INFERIDO.
