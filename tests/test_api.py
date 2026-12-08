import numpy as np
from fastapi.testclient import TestClient

from churn_ml.service.api import app, get_churn_service
from churn_ml.service.service import ChurnService


class _FakeModel:
    """Modelo determinístico leve para testar o contrato da API no CI sem depender do .pkl."""

    def predict_proba(self, df):
        is_high_risk = df["Contract"].iloc[0] == "Month-to-month"
        prob = 0.85 if is_high_risk else 0.12
        return np.array([[1.0 - prob, prob]])

    def predict(self, df):
        return np.array([1 if df["Contract"].iloc[0] == "Month-to-month" else 0])


def _override_service() -> ChurnService:
    return ChurnService(model=_FakeModel())


app.dependency_overrides[get_churn_service] = _override_service
client = TestClient(app)

HIGH_RISK_PAYLOAD = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.5,
    "TotalCharges": 191.0,
}

LOW_RISK_PAYLOAD = {
    **HIGH_RISK_PAYLOAD,
    "tenure": 60,
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "TechSupport": "Yes",
    "Contract": "Two year",
    "MonthlyCharges": 55.0,
    "TotalCharges": 3300.0,
}


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_high_risk_customer():
    response = client.post("/predict", json=HIGH_RISK_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["churn_pred"] == 1
    assert 0.0 <= body["churn_probabilidade"] <= 1.0
    assert body["nivel_risco"] == "Alto"


def test_predict_low_risk_customer():
    response = client.post("/predict", json=LOW_RISK_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["churn_pred"] == 0
    assert 0.0 <= body["churn_probabilidade"] <= 1.0
    assert body["nivel_risco"] == "Baixo"


def test_predict_rejects_invalid_payload():
    invalid_payload = {**HIGH_RISK_PAYLOAD, "tenure": -5}
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422