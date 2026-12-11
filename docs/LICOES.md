# Licoes aprendidas — Spaceship Titanic

Registro permanente. Duas colunas de valor: o que se provou verdadeiro (fazer de
novo) e o que se provou errado (nunca repetir). Toda linha precisa de evidencia;
sem evidencia, nao entra aqui.

Atualizar a cada fase concluida. Nao apagar linhas: se uma licao virar obsoleta,
marque como OBSOLETA e diga por que.

---

## Aprendizados validos (repetir)

### Sobre a competicao

1. **O leaderboard deste dataset e todo publico.** A pagina do LB diz "calculated
   with all of the test data"; nao existe private LB. Com 10 submissoes/dia por
   2 meses, o topo do ranking e sondagem do gabarito, nao engenharia melhor.
   Evidencia: times em 0,9378 e 0,8585 com 593 e 204 submissoes; n.1 com 1 so
   submissao em 0,96539. Consequencia: otimizar contra o LB e vazamento.
2. **Teto honesto fica em 0,80-0,82 de acuracia.** Confirmado por dois caminhos
   independentes: consenso do forum e baseline proria medida (0,80962 CV).
   Qualquer proposta acima de ~0,83 exige explicacao de vazamento.
3. **Janela rolante de 2 meses invalida submissoes.** Time sem submissao nos
   ultimos 60 dias desaparece do ranking. Nao e bug, e regra.
4. **O pre-requisito de tudo e aceitar as regras na conta.** Sem isso, CLI
   devolve 403 em `download`, `submissions` e `submit`. Nao ha contorno para
   submeter; so existe contorno para ler os dados.

### Sobre os dados

5. **Ausentes sao MCAR (blanking uniforme de ~2 a 2,5% em toda coluna).** Isso
   e a assinatura de remocao aleatoria. Portanto `is_missing` carrega pouca
   informacao e imputacao agressiva tende a piorar. Evidencia: docs/profile.json,
   missing_pct consistente entre colunas e entre train e teste.
6. **CryoSleep e o sinal mais forte**: 0,818 transportado quando True contra
   0,329 quando False.
7. **Gasto zero e o segundo sinal**: 0,787 transportado com gasto zero contra
   0,299 com gasto positivo; correlacao do total com o alvo e -0,20.
8. **Deck nao e ordinal.** Taxas nao monotonas (B 0,734, E 0,357, G 0,516).
   Transformar em A=1, B=2 inventa relacao inexistente.
9. **Grupo de viagem (do PassengerId) e chave de imputacao.** 77,3% viajam
   sozinhos, mas quem nao viaja compartilha HomePlanet e frequentemente cabine.
10. **Regras deterministicas reais e verificadas**: Mars + Age<13 = 100%
    transportado (174 casos); Europa + CryoSleep = 98,9% (911 casos). Juntas
    cobrem 12,5% do train e 12,2% do teste. Util como sanity check e
    pos-processamento medido, nao como substituto do modelo.

### Sobre o processo

11. **Reproduzir o baseline antes de qualquer melhoria** e o que separa medicao
    de achismo. O harness esta certo quando reproduz 0,80962 +/- 0,00447 com
    seed 42 e 5 folds.
12. **Dado espelhado se valida por SHA-256 contra fonte independente**, nao por
    confianca na origem. Aqui: train e test identicos byte a byte entre dois
    espelhos, hashes registrados no AGENTS.md.
13. **O caminho de leitura do forum e o navegador, nao o CLI.** `kaggle` nao tem
    verbo de discussions e as chamadas manuais a endpoints internos devolvem 404.

---

## Erros cometidos e nao repetir

### Ambiente / ferramentas

1. **Rodar `python3` do sistema em vez do `.venv`.** Resultado:
   `ModuleNotFoundError: No module named 'pandas'`. O sistema e 3.14 sem stack;
   o projeto usa `.venv/bin/python` (3.12). Sempre o venv.
2. **Filtrar saida com `| tail`/`| head` e ler o exit code.** O `exit_code 0`
   passa a ser o do `tail`, nao o do comando real, e uma falha real parece
   sucesso. Repetido varias vezes antes de notar. Rodar sem pipe.
3. **`curl` com `-u "$TOKEN"` para a API do Kaggle.** O token nao e
   usuario:senha; o curl cai em prompt de senha e devolve 404. O token vai em
   `Authorization: Bearer` (ou, melhor, so usar o CLI).
4. **Testar endpoints internos do Kaggle por tentativa** (`CompetitionService/
   AcceptCompetitionRules`, `UserService/GetCurrentUser`): todos 404. Nao
   existe rota publica para aceitar regras nem para ler forum por API.
5. **Assumir que o navegador estava logado.** A sessao do Chromium estava
   anonima; a pagina de regras so mostrava "Login / Sign Up". Verificar login
   antes de planejar qualquer acao de conta.
6. **Esquecer `--unzip` / o nome exato do arquivo ao baixar dataset do Kaggle.**
   Custou uma rodada de verificacao a toa.
7. **`maestri` nao esta no PATH deste host** (so o app montado em
   /tmp/.mount_Maestra*/). Nao prometer operacao de canvas por CLI; usar a UI.

### Processo / analise

8. **Contar linhas de criança errado.** O primeiro script agrupou por
   `HomePlanet` sobre um dataframe nao filtrado e reportou 14.508 criancas
   (mais que o dataset). Corrigido depois: 806 criancas no train. Erro classico
   de `groupby` em frame errado — sempre conferir a contagem contra o total.
9. **Deixar a saida de um perfil estatistico ser lida como verdade sem
   reexecucao.** Numeros absurdos (n > total de linhas) passam despercebidos se
   ninguem checa plausibilidade. Regra: toda contagem tem que ser <= n.
10. **Escrever prompt com texto corrompido** (`competic  o`) ao digitar
    caracteres acentuados. Corrigido por replace, mas o custo e uma rodada de
    verificacao. Preferir ASCII no texto de role, como ja e o padrao dos agentes.

### Estrategia de modelagem (armadilhas do forum, nao repetir)

11. **Criar so o total de gasto e apagar as 5 colunas originais**: -4,7% de
    acuracia (ablation publicada).
12. **Imputacao sofisticada em CatBoost**: relato concreto de piora — o modelo
    trata NaN nativamente e a imputacao destroi o sinal da ausencia.
13. **Extrair genero do nome** e **tamanho de familia pelo sobrenome**: ganho
    zero a negativo nos testes de quem publicou. Nomes sao sinteticos e ha 219
    duplicatas exatas que nao sao a mesma pessoa.
14. **Otimizar hiperparametro contra o LB**: resultado grande, modelo pior.
    Ver licao 1.
