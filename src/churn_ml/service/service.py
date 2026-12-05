from pathlib import Path

import joblib
import pandas as pd

from churn_ml.config import (
    ALL_FEATURES,
    CHAMPION_MODEL_PATH,
    HIGH_RISK_THRESHOLD,
    LOW_RISK_THRESHOLD,
)
from churn_ml.service.schemas import ChurnPredictionOutput, CustomerInput


class ChurnService:
    """Encapsula o modelo treinado e aplica regras de negócio para predição de churn."""

    def __init__(self, model_path: Path = CHAMPION_MODEL_PATH, model=None) -> None:
        self.model_path = model_path
        self.model = model if model is not None else self._load_model(model_path)

    @staticmethod
    def _load_model(model_path: Path):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Modelo não encontrado em {model_path}. "
                "Execute 'poetry run python -m churn_ml.model.pipeline' ou 'poetry run dvc pull'."
            )
        return joblib.load(model_path)

    @staticmethod
    def classify_risk(probability: float) -> tuple[str, str]:
        """Classifica a probabilidade em faixa de risco e ação recomendada."""
        if probability < LOW_RISK_THRESHOLD:
            return "Baixo", "Manter acompanhamento padrão de relacionamento."
        if probability <= HIGH_RISK_THRESHOLD:
            return "Médio", "Enviar pesquisa de satisfação e oferecer benefício preventivo."
        return (
            "Alto",
            "Contato prioritário da equipe de retenção com oferta de fidelidade anual.",
        )

    def predict(self, customer: CustomerInput) -> ChurnPredictionOutput:
        """Executa inferência para um único cliente validado pelo schema Pydantic."""
        input_df = pd.DataFrame([customer.model_dump()])[ALL_FEATURES]
        probability = float(self.model.predict_proba(input_df)[0][1])
        prediction = int(self.model.predict(input_df)[0])
        risk_level, action = self.classify_risk(probability)

        return ChurnPredictionOutput(
            churn_pred=prediction,
            churn_probabilidade=round(probability, 4),
            nivel_risco=risk_level,
            acao_recomendada=action,
        )