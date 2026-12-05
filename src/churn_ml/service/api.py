from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI

from churn_ml.service.schemas import ChurnPredictionOutput, CustomerInput
from churn_ml.service.service import ChurnService

app = FastAPI(
    title="ChurnGuard API",
    description="Serviço de predição de evasão de clientes (Telco Customer Churn).",
    version="0.1.0",
)


@lru_cache(maxsize=1)
def get_churn_service() -> ChurnService:
    """Carrega e mantém em cache a instância única do ChurnService."""
    return ChurnService()


@app.get("/health")
def health() -> dict:
    """Endpoint de verificação de saúde do serviço."""
    return {"status": "ok", "service": "ChurnGuard API"}


@app.post("/predict", response_model=ChurnPredictionOutput)
def predict(
    customer: CustomerInput,
    service: Annotated[ChurnService, Depends(get_churn_service)],
) -> ChurnPredictionOutput:
    """Recebe os dados de um cliente e retorna a predição de risco de churn."""
    return service.predict(customer)