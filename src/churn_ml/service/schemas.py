from typing import Literal

from pydantic import BaseModel, Field


class CustomerInput(BaseModel):
    """Atributos de entrada de um cliente para predição de churn."""

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(..., ge=0, description="Meses de permanência na empresa")
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(..., ge=0.0, description="Valor da fatura mensal")
    TotalCharges: float = Field(..., ge=0.0, description="Valor total acumulado")


class ChurnPredictionOutput(BaseModel):
    """Resposta padronizada da API de predição de churn."""

    churn_pred: int
    churn_probabilidade: float
    nivel_risco: Literal["Baixo", "Médio", "Alto"]
    acao_recomendada: str

