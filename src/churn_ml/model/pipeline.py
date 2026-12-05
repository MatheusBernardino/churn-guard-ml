import hashlib
import json
import logging
import platform
import subprocess
import uuid
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn import metrics
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from churn_ml.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    CHAMPION_MODEL_PATH,
    CV_FOLDS,
    FIGURES_DIR,
    NUMERIC_FEATURES,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    SCORING_METRIC,
    TARGET_COLUMN,
    TEST_SIZE,
)

logger = logging.getLogger(__name__)

def build_preprocessor() -> ColumnTransformer:
    """Cria o pré-processador de colunas numéricas e categóricas."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def get_candidate_models() -> tuple[dict, dict]:
    """Retorna os 4 modelos candidatos e seus respectivos grids de hiperparâmetros."""
    models = {
        "LRC": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "RFC": RandomForestClassifier(random_state=RANDOM_STATE),
        "GBC": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "SVC": SVC(probability=True, random_state=RANDOM_STATE),
    }
    param_grids = {
        "LRC": {"clf__C": [0.01, 0.1, 1.0, 10.0]},
        "RFC": {
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [5, 10, None],
            "clf__min_samples_leaf": [1, 4],
        },
        "GBC": {
            "clf__n_estimators": [100, 200],
            "clf__learning_rate": [0.05, 0.1],
            "clf__max_depth": [3, 5],
        },
        "SVC": {"clf__C": [0.1, 1.0, 10.0]},
    }
    return models, param_grids


def extract_model_metrics_scores(
    y_test: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray
) -> dict:
    """Extrai métricas completas de classificação no conjunto de teste."""
    return {
        "accuracy_score": float(metrics.accuracy_score(y_test, y_pred)),
        "roc_auc_score": float(metrics.roc_auc_score(y_test, y_proba)),
        "f1_score": float(metrics.f1_score(y_test, y_pred)),
        "precision_score": float(metrics.precision_score(y_test, y_pred)),
        "recall_score": float(metrics.recall_score(y_test, y_pred)),
        "matthews_corrcoef": float(metrics.matthews_corrcoef(y_test, y_pred)),
        "brier_score_loss": float(metrics.brier_score_loss(y_test, y_proba)),
        "confusion_matrix": metrics.confusion_matrix(y_test, y_pred).tolist(),
        "por_classe": {
            "0_retido(nao cancelou)": {
                "recall": float(metrics.recall_score(y_test, y_pred, pos_label=0)),
                "suporte": int((y_test == 0).sum()),
            },
            "1_churn": {
                "recall": float(metrics.recall_score(y_test, y_pred, pos_label=1)),
                "suporte": int((y_test == 1).sum()),
            },
        },
    }

def do_benchmark(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict:
    """Executa GridSearchCV com StratifiedKFold para cada modelo candidato."""
    models, param_grids = get_candidate_models()
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = {}

    for name, estimator in models.items():
        logger.info("Treinando candidato: %s", name)
        pipeline = ImbPipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                ("clf", estimator),
            ]
        )
        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grids[name],
            cv=cv,
            scoring=SCORING_METRIC,
            n_jobs=-2, # todos os nucleos -1, mudar para 1 caso queira usar apenas 1 nucleo.
        )
        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_
        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)[:, 1]
        scores = extract_model_metrics_scores(y_test, y_pred, y_proba)

        results[name] = {
            "cv_roc_auc": float(grid.best_score_),
            "best_params": grid.best_params_,
            "scores": scores,
            "best_estimator": best_model,
        }
        logger.info(
            "  %s -> CV ROC-AUC=%.4f | Test ROC-AUC=%.4f | Recall(Churn)=%.4f",
            name,
            grid.best_score_,
            scores["roc_auc_score"],
            scores["recall_score"],
        )

    return results


def select_best_model(benchmark_results: dict) -> str:
    """Seleciona o modelo campeão pela maior média de ROC-AUC na validação cruzada."""
    return max(benchmark_results, key=lambda name: benchmark_results[name]["cv_roc_auc"])

def save_feature_importance_plot(
    champion_pipeline: ImbPipeline,
    model_name: str,
    output_path: Path = FIGURES_DIR / "feature_importance.png",
) -> Path | None:
    """Salva gráfico de barras horizontais com os top 10 atributos do modelo campeão."""
    clf = champion_pipeline.named_steps["clf"]
    feature_names = champion_pipeline.named_steps["preprocess"].get_feature_names_out()

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        xlabel = "Importância (feature_importances_)"
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
        xlabel = "Importância Absoluta (|coef_|)"
    else:
        logger.info("Modelo %s não expõe importância direta de atributos.", model_name)
        return None

    top_idx = np.argsort(importances)[-10:]
    top_features = [f.replace("num__", "").replace("cat__", "") for f in feature_names[top_idx]]
    top_values = importances[top_idx]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top_features, top_values, color="#4C72B0")
    ax.set_title(f"Top 10 Atributos Mais Relevantes — Modelo Campeão ({model_name})")
    ax.set_xlabel(xlabel)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def save_reports_and_model(
    benchmark_results: dict,
    best_model_name: str,
    dataset_path: Path = PROCESSED_DATA_PATH,
    model_path: Path = CHAMPION_MODEL_PATH,
) -> Path:
    """Salva o modelo campeão (.pkl) e todos os relatórios de avaliação em reports/."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    champion_info = benchmark_results[best_model_name]
    joblib.dump(champion_info["best_estimator"], model_path)

    # 1. Tabela de benchmark (CSV)
    rows = []
    for name, info in benchmark_results.items():
        sc = info["scores"]
        rows.append(
            {
                "model": name,
                "cv_roc_auc": round(info["cv_roc_auc"], 4),
                "test_roc_auc": round(sc["roc_auc_score"], 4),
                "test_recall_churn": round(sc["recall_score"], 4),
                "test_precision_churn": round(sc["precision_score"], 4),
                "test_f1": round(sc["f1_score"], 4),
                "test_accuracy": round(sc["accuracy_score"], 4),
                "best_params": json.dumps(info["best_params"]),
            }
        )
    benchmark_df = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False)
    benchmark_df.to_csv(REPORTS_DIR / "benchmark_results.csv", index=False)

    # 2. Métricas do campeão (JSON)
    metrics_payload = {
        "model_name": best_model_name,
        "dataset_id": "telco-churn-v1",
        "protocolo": f"Split estratificado {int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)} fixo + StratifiedKFold({CV_FOLDS})",
        "random_state": RANDOM_STATE,
        **champion_info["scores"],
    }
    (REPORTS_DIR / "metrics.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # 3. Manifesto do modelo (JSON)
    manifest_payload = {
        "model_name": best_model_name,
        "run_id": str(uuid.uuid4()),
        "git_commit": _get_git_commit(),
        "dataset_id": "telco-churn-v1",
        "dataset_sha256": _sha256(dataset_path),
        "artifact_path": str(model_path.relative_to(model_path.parents[1])),
        "artifact_sha256": _sha256(model_path),
        "best_params": champion_info["best_params"],
        "ambiente": {
            "python": platform.python_version(),
            "plataforma": platform.platform(),
        },
    }
    (REPORTS_DIR / "modelo.json").write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # 4. Relatório comparativo curto (Markdown)
    table_lines = [
        "| Modelo | CV ROC-AUC | Teste ROC-AUC | Recall (Churn) | Precision (Churn) | F1-Score | Acurácia |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, row in benchmark_df.iterrows():
        table_lines.append(
            f"| **{row['model']}** | {row['cv_roc_auc']:.4f} | {row['test_roc_auc']:.4f} | "
            f"{row['test_recall_churn']:.4f} | {row['test_precision_churn']:.4f} | "
            f"{row['test_f1']:.4f} | {row['test_accuracy']:.4f} |"
        )

    comparacao_md = (
        "# Comparação de Modelos — Telco Customer Churn\n\n"
        "## Resultados do Benchmark (Mesma Partição de Teste 80/20)\n\n"
        + "\n".join(table_lines)
        + "\n\n## Decisão\n\n"
        f"**Modelo Campeão Selecionado:** `{best_model_name}` "
        f"(maior ROC-AUC médio na validação cruzada: **{champion_info['cv_roc_auc']:.4f}**, "
        f"ROC-AUC no teste: **{champion_info['scores']['roc_auc_score']:.4f}** "
        f"e Recall de Churn: **{champion_info['scores']['recall_score']:.4f}**).\n"
    )
    (REPORTS_DIR / "comparacao.md").write_text(comparacao_md, encoding="utf-8")

    return model_path

def run_model_pipeline(dataset_path: Path = PROCESSED_DATA_PATH) -> Path:
    """Executa benchmark dos 4 candidatos, seleciona o campeão e exporta artefatos."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    logger.info("[Step-1] Carregando dataset processado e dividindo treino/teste (80/20)")
    df = pd.read_parquet(dataset_path)
    X = df[ALL_FEATURES]
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    logger.info("[Step-2] Executando benchmark com GridSearchCV (LRC, RFC, GBC, SVC)")
    benchmark_results = do_benchmark(X_train, X_test, y_train, y_test)
    best_model_name = select_best_model(benchmark_results)
    logger.info("Modelo campeão selecionado: %s", best_model_name)

    logger.info("[Step-3] Salvando modelo campeão (.pkl), relatórios e gráfico de importância")
    model_path = save_reports_and_model(benchmark_results, best_model_name, dataset_path)
    save_feature_importance_plot(
        benchmark_results[best_model_name]["best_estimator"], best_model_name
    )
    logger.info("Pipeline de modelos concluída! Artefato: %s", model_path)
    return model_path


if __name__ == "__main__":
    run_model_pipeline()

