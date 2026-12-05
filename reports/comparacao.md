# Comparação de Modelos — Telco Customer Churn

## Resultados do Benchmark (Mesma Partição de Teste 80/20)

| Modelo | CV ROC-AUC | Teste ROC-AUC | Recall (Churn) | Precision (Churn) | F1-Score | Acurácia |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GBC** | 0.8461 | 0.8347 | 0.6765 | 0.5500 | 0.6067 | 0.7669 |
| **LRC** | 0.8456 | 0.8328 | 0.7807 | 0.4983 | 0.6083 | 0.7328 |
| **RFC** | 0.8439 | 0.8277 | 0.7059 | 0.5570 | 0.6226 | 0.7726 |
| **SVC** | 0.8373 | 0.8196 | 0.7754 | 0.5124 | 0.6170 | 0.7441 |

## Decisão

**Modelo Campeão Selecionado:** `GBC` (maior ROC-AUC médio na validação cruzada: **0.8461**, ROC-AUC no teste: **0.8347** e Recall de Churn: **0.6765**).
