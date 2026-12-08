# ChurnGuard: Pipeline Ponta a Ponta para Predição de Evasão de Clientes

> **Universidade Federal do Ceará (UFC)** — Departamento de Computação (DC)  
> **Disciplina:** Engenharia de Sistemas Inteligentes (CK0444 – 2026.2)  
> **Professor:** Lincoln S. Rocha  

## Equipe

- **João Gabriel dos Santos Araujo** — Matrícula: `582584`
- **Kaleb Soares Souza** — Matrícula: `581511`
- **Matheus Bernardino de Sousa** — Matrícula: `422628`

---

## Visão Geral

O **ChurnGuard** é um sistema completo de aprendizado de máquina voltado para a **Predição de Churn de Clientes** utilizando a base pública *Telco Customer Churn* (IBM/Kaggle — 7.043 clientes). O objetivo é estimar a probabilidade de um cliente cancelar o serviço, classificar o risco em faixas de negócio (`Baixo`, `Médio`, `Alto`) e sugerir ações preventivas de retenção via API REST.

### Arquitetura em 3 Módulos

```mermaid
flowchart LR
    A["Dados Brutos (CSV)<br/>data/raw/"] --> B["Módulo 1: Pipeline de Dados<br/>src/churn_ml/data/pipeline.py"]
    B --> C["Dataset Limpo (.parquet)<br/>data/processed/"]
    C --> D["Módulo 2: Pipeline de Modelos<br/>src/churn_ml/model/pipeline.py"]
    D --> E["Modelo Campeão (.pkl)<br/>models/champion_model.pkl"]
    E --> F["Módulo 3: Serviço REST (FastAPI)<br/>src/churn_ml/service/api.py"]
    F --> G["Cliente / Demo<br/>notebooks/02_api_demo.ipynb"]
```

1. **Módulo 1 — Pipeline de Dados (`src/churn_ml/data/`):** extração automática do dataset bruto (`extract.py`), limpeza, tratamento de inconsistências, validação de schema, carga em `.parquet` (`pipeline.py`) e geração de manifesto com hash SHA-256 (`reports/data_manifest.json`).
2. **Módulo 2 — Pipeline de Modelos (`src/churn_ml/model/`):** divisão estratificada 80/20, `ImbPipeline` (`ColumnTransformer` + `SMOTE` + classificador) para evitar *data leakage*, benchmark com `GridSearchCV` (5 folds) entre 4 modelos (`LRC`, `RFC`, `GBC`, `SVC`), geração de relatórios (`reports/`) e exportação do modelo campeão (`models/champion_model.pkl`).
3. **Módulo 3 — Serviço REST (`src/churn_ml/service/`):** API em **FastAPI** separada em camadas (`schemas.py` com Pydantic, `service.py` com a classe `ChurnService` e `api.py` expondo `GET /health` e `POST /predict`), acompanhada de demonstração ao vivo em `notebooks/02_api_demo.ipynb`.

---

## Módulo 1 — Análise Exploratória e Racional de Limpeza

A análise exploratória completa está em `notebooks/01_eda.ipynb`. A partir dela, definimos o racional de tratamento aplicado em `src/churn_ml/data/pipeline.py`:

- **Remoção de `customerID`:** identificador único em 100% dos 7.043 registros, sem poder preditivo.
- **Tratamento de `TotalCharges`:** veio como texto (`object`) devido a **11 registros com espaço em branco (`" "`)**, todos referentes a clientes recém-chegados (`tenure = 0`, sem primeira fatura fechada — 0,15% da base). Convertemos a coluna para `float` e descartamos esses 11 registros (`7.043 → 7.032`).
- **Padronização de texto e alvo:** remoção de espaços laterais nas colunas categóricas e mapeamento binário da variável `Churn` (`Yes → 1`, `No → 0`).
- **Desbalanceamento identificado:** **73,5% (`No`) vs 26,5% (`Yes`)**, o que justifica priorizar **ROC-AUC** e **Recall** (em vez de acurácia isolada) e aplicar **SMOTE** apenas no treino.

![Distribuição da Variável Alvo](reports/figures/01_churn_distribution.png)

![Taxa de Churn por Contrato e Internet](reports/figures/02_contract_internet_churn.png)

---

## Módulo 2 — Benchmark de Modelos e Seleção do Campeão

Todos os 4 candidatos foram avaliados sobre a mesma partição estratificada de teste (20%, `random_state=42`), com `StandardScaler`, `OneHotEncoder` e `SMOTE` encapsulados dentro do `ImbPipeline` no `GridSearchCV` (5 folds, otimizando `roc_auc`):

| Modelo | CV ROC-AUC | Teste ROC-AUC | Recall (Churn) | Precision (Churn) | F1-Score | Acurácia |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GBC 🏆** | **0.8461** | **0.8347** | 0.6765 | 0.5500 | 0.6067 | 0.7669 |
| **LRC** | 0.8456 | 0.8328 | **0.7807** | 0.4983 | 0.6083 | 0.7328 |
| **RFC** | 0.8439 | 0.8277 | 0.7059 | **0.5570** | **0.6226** | **0.7726** |
| **SVC** | 0.8373 | 0.8196 | 0.7754 | 0.5124 | 0.6170 | 0.7441 |

- **Modelo Campeão:** **`GBC` (*Gradient Boosting Classifier*)** com `learning_rate=0.1`, `max_depth=3` e `n_estimators=100` — maior `ROC-AUC` na validação cruzada (`0.8461`) e no teste (`0.8347`), com probabilidades bem calibradas (`brier_score_loss = 0.1506`) para classificar as faixas de risco na API.
- **Relatórios gerados automaticamente:** `reports/benchmark_results.csv`, `reports/metrics.json`, `reports/modelo.json` e `reports/comparacao.md`.

![Top 10 Atributos Mais Relevantes](reports/figures/feature_importance.png)

---

## Estrutura de Diretórios

```text
churn-guard-ml/
├── .dvc/                      # Configuração do DVC e remoto local (../dvc-storage)
├── .dvcignore                 # Padrões ignorados pelo DVC
├── .github/workflows/ci.yml   # CI no GitHub Actions (ruff + pytest)
├── data/
│   ├── raw/                   # CSV bruto imutável (telco_churn_raw.csv.dvc)
│   └── processed/             # Dataset limpo em .parquet (telco_clean.parquet.dvc)
├── models/                    # Modelo campeão .pkl (champion_model.pkl.dvc)
├── notebooks/
│   ├── 01_eda.ipynb           # Análise Exploratória de Dados
│   └── 02_api_demo.ipynb      # Cliente de demonstração ao vivo da API
├── reports/
│   ├── figures/               # Gráficos da EDA e importância de atributos
│   ├── data_manifest.json     # Estatísticas e SHA-256 do dataset processado
│   ├── benchmark_results.csv  # Comparativo completo dos 4 modelos
│   ├── metrics.json           # Métricas finais do campeão no teste
│   ├── modelo.json            # Manifesto do modelo (commit, SHA-256, ambiente)
│   └── comparacao.md          # Resumo comparativo e decisão do campeão
├── src/churn_ml/
│   ├── config.py              # Caminhos, features e constantes centralizadas
│   ├── data/                  # Extração (extract.py) e limpeza (pipeline.py)
│   ├── model/                 # Benchmark, GridSearchCV e exportação (pipeline.py)
│   └── service/               # Schemas Pydantic, ChurnService e FastAPI (api.py)
├── tests/                     # Testes automatizados (pytest)
└── pyproject.toml             # Dependências gerenciadas com Poetry
```

---

## Como Executar

### 1. Instalação das dependências (Poetry)
```bash
poetry install --extras dev
```

### 2. Módulo 1 — Pipeline de Dados
Baixa automaticamente o CSV bruto (se ainda não existir localmente), limpa, valida e gera `data/processed/telco_clean.parquet`:
```bash
poetry run python -m churn_ml.data.pipeline
```

### 3. Módulo 2 — Pipeline de Modelos
Executa o benchmark dos 4 classificadores, salva os relatórios em `reports/` e exporta `models/champion_model.pkl`:
```bash
poetry run python -m churn_ml.model.pipeline
```

### 4. Módulo 3 — Serviço (API REST e Demonstração)
Com o modelo `models/champion_model.pkl` gerado (ou restaurado via `poetry run dvc pull`), inicie o servidor da API e mantenha o terminal aberto:

```bash
poetry run uvicorn churn_ml.service.api:app --reload --port 8000
```

Com o servidor rodando, você pode testar de duas formas:
- **Swagger UI (interativo no navegador):** acesse `http://127.0.0.1:8000/docs`.
- **Notebook cliente de demonstração:** abra e execute todas as células de `notebooks/02_api_demo.ipynb`, que envia requisições `GET /health` e `POST /predict` para `http://127.0.0.1:8000` testando perfis de baixo risco (`2,18% → Baixo`) e alto risco (`92,19% → Alto`).

### 5. Testes Automatizados e Lint
```bash
poetry run ruff check src tests
poetry run pytest -v
```

### 6. Versionamento de Dados e Modelos (DVC)
Os artefatos de dados (`data/raw/telco_churn_raw.csv`, `data/processed/telco_clean.parquet`) e o binário do modelo campeão (`models/champion_model.pkl`) são rastreados via DVC no remoto configurado em `.dvc/config`, vinculados às tags Git `dados-v1` e `modelo-v1`:
```bash
poetry run dvc status
poetry run dvc pull
```
