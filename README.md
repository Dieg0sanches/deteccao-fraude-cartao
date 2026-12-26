# Detecção de fraude em cartão de crédito

## O problema

O objetivo é identificar transações fraudulentas na base [creditcard.csv](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv), lida diretamente pelo link no notebook. Apenas 0,17% das transações são fraude. Um modelo que respondesse "não é fraude" para tudo teria mais de 99% de acurácia sem encontrar nenhuma fraude. Por isso, a avaliação usa as métricas da classe de fraude:

- **Recall:** quantas das fraudes reais foram encontradas.
- **Precisão:** quantas das transações marcadas eram mesmo fraude.
- **F1:** equilíbrio entre as duas.

## Preparação dos dados

- Criação de `Amount_log` com `np.log1p`.
- Separação de 70% para treino e 30% para teste, com `stratify`.
- Padronização dentro de Pipelines, ajustada somente com dados de treino.
- Undersampling e SMOTE aplicados somente no treino.

## Comparação dos modelos (classe de fraude)

| Modelo | Recall | Precisão | F1 |
|---|---|---|---|
| Regressão logística (0,5) | 0.68 | 0.86 | 0.76 |
| Regressão logística com Pipeline (0,3) | 0.66 | 0.80 | 0.72 |
| Undersampling + regressão logística | 0.88 | 0.06 | 0.11 |
| SMOTE + regressão logística | 0.88 | 0.06 | 0.12 |
| Random Forest | 0.76 | 0.83 | 0.80 |
| XGBoost | 0.78 | 0.94 | 0.85 |
| XGBoost (GridSearchCV) | 0.82 | 0.61 | 0.70 |


Escolhi o XGBoost porque teve o melhor equilíbrio para a classe de fraude: recall de 0,78, precisão de 0,94 e F1 de 0,85. Ele encontrou cerca de 8 em cada 10 fraudes reais e, das transações que marcou, cerca de 9 em cada 10 eram mesmo fraude.

## Limiar de decisão

Foi testado o limiar de 0,3 (em vez de 0,5) na regressão logística com Pipeline, para encontrar mais fraudes, aceitando mais alarmes falsos.

Testei o limiar de 0,3 na regressão logística com Pipeline para encontrar mais fraudes. O recall foi de 0.66 e a precisão de 0.80, contra 0.68 e 0.86 da regressão logística inicial, com limiar 0,5. Parte da diferença pode vir da padronização, usada só no Pipeline. 
O limiar foi avaliado no conjunto de teste, o que é uma limitação.

Limitação: o limiar foi avaliado no conjunto de teste, sem um conjunto de validação separado.

## O que o SHAP mostrou

As explicações foram feitas com o XGBoost (sem GridSearchCV).

As variáveis que mais pesaram foram V4, V14 e V12.

Nesta transação, V14 e V4 foram o que mais empurrou para fraude.

As variáveis V1 a V28 vêm de uma transformação PCA, então não têm um significado de negócio direto.

## O que mudei

Comparei undersampling com SMOTE e ampliei o GridSearchCV com "scale_pos_weight".

## Como executar

Abra `deteccaodefraude.ipynb` no Google Colab e execute todas as células em ordem.
