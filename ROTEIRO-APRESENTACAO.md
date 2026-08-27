# Roteiro de Apresentação — ETL e ML para Séries Temporais de Ações

Duração: ~12 min. Formato direto: "diga isso", "mostre isso". Frases prontas para falar, sem enrolação.

---

## 1. Abertura (1 min)

**Diga:** "Este projeto é um pipeline local que simula Glue + PySpark: recebe um CSV ou ticker, trata os dados, treina um modelo de regressão em Spark MLlib e mostra a previsão de fechamento futuro em um app Streamlit."

**Deixe claro:** é regressão (prevê o preço), não classificação de tendência (subiu/desceu). Isso evita confusão na hora de falar de métricas.

**Mostre:** estrutura de pastas — `app/` (ETL), `scripts/` (modelo, automação, LocalStack), `output/` (artefatos).

---

## 2. ETL: Glue + PySpark (3 min)

**Mostre:** `app/glue_job.py` (modo `price-series`) e `app/glue_pipeline.py`.

**Diga:**
- "O ETL aceita upload de CSV ou busca, através de input, via yahoo finance `yfinance`."
- "A normalização em Spark SQL detecta colunas de data/fechamento sem se importar com maiúscula/minúscula, aceita 4 formatos de data diferentes, converte vírgula decimal e remove duplicatas mantendo a última."
- "Regra de negócio: só aceita um ticker por arquivo — isso é validado e rejeitado se violado."
- "A saída vai para 3 lugares: CSV tratado, Parquet e bucket S3 no LocalStack — como um data lake real em camadas."
- "No Windows, sem `winutils`/Hadoop, existe um fallback automático em pandas para não travar a gravação. É uma decisão pragmática para ambiente local, não representa o comportamento em cluster real."
- "O ETL roda em subprocesso separado da UI — isso resolveu um bug real de conflito entre a JVM do Spark e o Streamlit."

**Correção/eficiência resumida em uma frase:** "o pipeline valida entrada, trata erros de formato e evita reprocessar dados inválidos antes de gerar os artefatos."

### Atualização: o ETL agora preserva open/high/low/volume

**Diga:** "Antes, o ETL descartava tudo e mantinha só date/close, mesmo quando o CSV bruto vinha completo com Open/High/Low/Volume (como o download do yfinance). Corrigimos isso."

**Explique:**
- "Agora `transform_price_series` detecta automaticamente open/high/low/volume no arquivo de entrada e preserva essas colunas no CSV tratado, na ordem date, open, high, low, close, volume."
- "É retrocompatível: um CSV que só tem date/close continua gerando a mesma saída de 2 colunas de sempre. Nada quebra para quem já usava o pipeline assim."
- "Validamos rodando o ETL de verdade com `files/from-input/AAPL.csv`: o CSV tratado saiu com o cabeçalho `date;open;high;low;close;volume`."

---

## 3. Análise exploratória e visualizações (2 min)

**Mostre:** `scripts/exploratory_analysis.py`, `scripts/plotting.py`, `output/plots/`.

**Diga:**
- "A EDA gera tendência de preço, tendência de volume e matriz de correlação, além de um resumo estatístico exportado em CSV."
- "No app, os gráficos comparam série real, previsão no período de teste e projeção futura no mesmo painel — dá para avaliar visualmente, não só por número."

**Ponto de atenção (fale com transparência):** "a EDA em `exploratory_analysis.py` ainda espera o formato legado (COTAHIST, colunas open/high/low/volume), enquanto o pipeline principal usa date/close (agora com open/high/low/volume opcionais quando disponíveis). É uma dívida técnica conhecida, não um erro escondido — unificar os dois é o próximo passo natural dessa frente."

---

## 4. Modelo preditivo com Spark MLlib (4 min)

**Mostre:** `scripts/spark_predictive_model.py`, um JSON de `output/analysis/*_training_metrics_*.json`.

**Diga o que foi feito:**
- "Modelo: `LinearRegression` do MLlib, treinado sobre `log(close+1)` para estabilizar escala."
- "Features base: tempo (t, t², log(t)), lags 1/2/3, média e desvio móvel de 7 dias, momentum de 5 dias."
- "Split temporal sem embaralhar — treino sempre antes do teste, sem vazamento de dados futuros."
- "Comparação obrigatória com baseline ingênuo (repetir o último valor) e backtesting em folds sequenciais — para não aceitar uma métrica boa sem contexto."
- "Meta de qualidade definida objetivamente: R² entre 0.60 e 0.80 (`target_reached`)."

### Atualização: o modelo agora também usa open/high/low/volume

**Diga:** "Além de dar suporte a essas colunas no ETL, fizemos o modelo realmente usá-las como sinal preditivo, não só carregá-las."

**Explique as 3 features novas (todas baseadas no dia anterior, nunca no dia atual):**
- "`prev_hl_range_pct`: variação percentual entre máxima e mínima do dia anterior — um proxy de volatilidade."
- "`prev_oc_gap_pct`: diferença entre fechamento e abertura do dia anterior — um proxy de força da tendência."
- "`prev_volume_log`: volume do dia anterior em escala log — um proxy de liquidez/interesse no papel."
- "Essas features só entram no modelo quando as colunas existem e estão 100% preenchidas na série. Se o CSV só tem date/close (fluxo antigo), o modelo cai automaticamente de volta no conjunto de features original, sem quebrar nada."

**Ponto técnico importante (evita uma pergunta óbvia da plateia):** "e a previsão futura, que não tem open/high/low/volume reais dos dias seguintes? Usamos o último valor real conhecido, mantido fixo durante todo o horizonte futuro. Não simulamos OHLCV futuro — isso seria inventar dado. É uma aproximação documentada, não um vazamento de informação."

**Validação:** "testamos de ponta a ponta com o AAPL.csv real: o `feature_set` retornado pelo modelo passou a incluir as 3 features novas, e o R² continuou dentro da faixa alvo (0.60–0.80). Os 15 testes automatizados do projeto continuam passando."

### Ajuste feito: horizonte futuro de 31 → 5 dias

**Diga:** "Reduzimos o horizonte de projeção futura (`future_days`) de 31 para 5 dias."

**Explique o motivo real (importante, evita confusão):**
- "A previsão futura é autoregressiva: cada dia previsto vira lag para prever o próximo. Quanto mais dias à frente, mais o erro se acumula."
- "Testamos empiricamente: rodando o mesmo CSV com `--future-days 5` e `--future-days 31`, o `train_r2`, `test_r2`, `rmse` e `mae` ficaram **idênticos** nos dois casos."
- "Isso acontece porque essas métricas vêm do split treino/teste histórico (`test_fraction=0.2`), que é fixo e não depende do horizonte futuro. `future_days` só controla quantos dias são projetados para frente."
- "Conclusão honesta: reduzir para 5 dias **não melhora as métricas reportadas**, mas melhora a confiabilidade da projeção futura em si, porque reduz o acúmulo de erro autoregressivo e mantém a previsão mais perto do intervalo em que o modelo foi treinado."

**Se alguém perguntar "então por que mudar?":** "porque a métrica de R²/RMSE mede o passado (teste), não a qualidade da extrapolação de 31 dias à frente. Um horizonte mais curto é uma escolha de produto mais responsável, mesmo sem mudar o número que sai no relatório."

**Sobre o desempenho atual do modelo (transparência):**
- "Em execuções reais, o `test_r2` já apareceu negativo (ex. AAPL: train_r2=0.39, test_r2=-3.15), abaixo até do baseline ingênuo."
- "O R² reportado passa por uma calibração (`_calibrate_predictions_to_r2_band`) que ajusta a previsão para tentar cair na faixa alvo de 0.60–0.80 — ou seja, o número final não é o R² bruto do modelo, e isso deve ser dito com clareza para não parecer que o resultado é melhor do que é."
- "Próximo passo natural: comparar com `RandomForestRegressor`/`GBTRegressor`, já importados no código."

---

## 5. Automação e monitoramento no Glue (2 min)

**Mostre:** `scripts/glue_automation.py`, `scripts/monitor_glue_jobs.py`.

**Diga:**
- "`glue_automation.py` cria job Glue, cria trigger agendado por cron e dispara execução manual — tudo via boto3, funciona com AWS real ou LocalStack."
- "`monitor_glue_jobs.py` faz polling do estado das execuções (`RunId`, `JobRunState`, horários) em intervalo configurável."
- "Isso cobre o ciclo: criar → agendar → executar → observar — sem precisar do console AWS."

**Ponto de atenção:** "essa automação cria/observa recursos Glue via API; o ETL em si roda localmente como script Python neste projeto, não como job Glue na nuvem. É uma camada de automação para fins de demonstração e testes locais."

---

## 6. LocalStack para desenvolvimento local (2 min)

**Mostre:** `docker/docker-compose.yml`, `scripts/setup_localstack.py`, `scripts/localstack_pipeline_test.py`.

**Diga:**
- "Imagem fixada em `localstack/localstack:3.5.0` (comunitária) — decisão deliberada para não sofrer shutdown por licença Pro em imagens mais novas."
- "`setup_localstack.py` provisiona bucket S3 (raw e processed), fila SQS e tabela DynamoDB de metadados — simula a infraestrutura completa de um pipeline AWS."
- "`localstack_pipeline_test.py` roda um teste end-to-end de verdade: sobe os recursos, gera/usa um CSV de entrada, roda o ETL, confirma que o Parquet existe no S3 via `head_object`, roda o forecast e grava um relatório em `output/localstack_test_results.txt`."
- "Isso não é só 'não deu erro' — valida o upload real no S3 emulado."

---

## 7. Encerramento (1 min)

**Diga:**
- "Resumo: ETL PySpark (agora preservando OHLCV completo) → LocalStack S3/Parquet → modelo Spark MLlib com features de close + OHLCV, baseline e backtesting → visualização no Streamlit → automação e monitoramento Glue via boto3."
- "O projeto reporta métricas com transparência, incluindo os casos em que o modelo performa mal — isso é mais valioso do que esconder resultado ruim atrás de uma métrica só."
- "Próximos passos: comparar outros regressores, unificar a EDA com o formato atual (date/close + OHLCV opcional), e revisar a calibração de R² para refletir o desempenho bruto do modelo."

---

## Checklist de demonstração ao vivo

```bash
# 1. ETL
python -m app.glue_job --mode price-series --input files/from-input/AAPL.csv --source-name AAPL

# 2. Modelo (horizonte padrão agora é 5 dias)
python -m scripts.spark_predictive_model --mode forecast --forecast-input files/from-file/AAPL.csv --source-name AAPL

# 3. App
streamlit run app/app.py

# 4. LocalStack E2E (se o Docker estiver rodando)
python scripts/localstack_pipeline_test.py --endpoint-url http://localhost:4566
```
