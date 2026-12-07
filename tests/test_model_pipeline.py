import numpy as np
import pandas as pd

from churn_ml.model.pipeline import extract_model_metrics_scores, select_best_model


def test_select_best_model_returns_highest_cv_roc_auc():
    benchmark_results = {
        "LRC": {"cv_roc_auc": 0.81},
        "GBC": {"cv_roc_auc": 0.85},
        "RFC": {"cv_roc_auc": 0.83},
    }
    assert select_best_model(benchmark_results) == "GBC"


def test_extract_model_metrics_scores_returns_expected_keys():
    y_test = pd.Series([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    y_proba = np.array([0.1, 0.6, 0.8, 0.9])

    scores = extract_model_metrics_scores(y_test, y_pred, y_proba)

    assert scores["recall_score"] == 1.0
    assert scores["accuracy_score"] == 0.75
    assert 0.0 <= scores["roc_auc_score"] <= 1.0
    assert "confusion_matrix" in scores
    assert "por_classe" in scores
