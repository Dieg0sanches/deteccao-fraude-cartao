# Detecção de fraude em cartão de crédito

Modelo de machine learning para identificar transações fraudulentas em uma base muito desbalanceada: apenas **0,17%** das transações são fraude.

## Resultado principal

O modelo escolhido, **XGBoost**, encontrou cerca de **8 em cada 10 fraudes** (recall 0,78). Das transações que marcou como fraude, cerca de **9 em cada 10** eram mesmo fraude (precisão 0,94).

## O problema

Em uma base assim, responder “não é fraude” para tudo daria mais de 99% de acurácia sem encontrar nenhuma fraude. Por isso, a avaliação usa as métricas da classe de fraude:

- **Recall:** quantas das fraudes reais foram encontradas.
- **Precisão:** quantas das transações marcadas eram mesmo fraude.
- **F1:** equilíbrio entre as duas.

Para o negócio, um recall baixo significa fraudes que passam, e uma precisão baixa significa clientes legítimos incomodados.

## Dados e preparação

- Base: [creditcard.csv](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv), lida diretamente pelo notebook.
- As variáveis V1 a V28 vêm de uma transformação PCA e não têm significado de negócio direto.
- Criação de `Amount_log` com `np.log1p`.
- Separação de 70% para treino e 30% para teste, com `stratify`.
- Padronização dentro de Pipelines, ajustada somente com dados de treino.
- Undersampling e SMOTE aplicados somente no treino.

## Comparação dos modelos (classe de fraude)

| Modelo | Recall | Precisão | F1 |
|---|---|---|---|
| Regressão logística (limiar 0,5) | 0,68 | 0,86 | 0,76 |
| Regressão logística com Pipeline (limiar 0,3) | 0,66 | 0,80 | 0,72 |
| Undersampling + regressão logística | 0,88 | 0,06 | 0,11 |
| SMOTE + regressão logística | 0,88 | 0,06 | 0,12 |
| Random Forest | 0,76 | 0,83 | 0,80 |
| **XGBoost** | **0,78** | **0,94** | **0,85** |
| XGBoost (GridSearchCV, otimizando recall) | 0,82 | 0,61 | 0,70 |

- **XGBoost** teve o melhor equilíbrio (maior F1).
- **Undersampling e SMOTE** elevaram o recall para 0,88, mas geraram muitos alarmes falsos.
- **GridSearchCV** aumentou o recall para 0,82, ao custo de uma queda grande na precisão.

## Limiar de decisão

Testei o limiar 0,3 na regressão logística com Pipeline, esperando encontrar mais fraudes. A comparação com a primeira regressão logística não isola o efeito do limiar, porque só o Pipeline usa padronização.

## Explicabilidade (SHAP)

Nas explicações do XGBoost (sem GridSearchCV), as variáveis que mais pesaram foram **V4, V14 e V12**. Na transação analisada individualmente, V14 e V4 foram as que mais empurraram a decisão para fraude.

## Limitações e próximos passos

- Modelo e limiar foram avaliados no próprio conjunto de teste. O próximo passo é usar um conjunto de validação ou validação cruzada.
- Comparar os limiares no mesmo modelo.
- Estimar o impacto financeiro das fraudes detectadas, das não detectadas e dos alarmes falsos.

## Tecnologias

Python, pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, SHAP e Matplotlib.

## Como executar

Abra `deteccaodefraude.ipynb` no Google Colab e execute todas as células em ordem.
