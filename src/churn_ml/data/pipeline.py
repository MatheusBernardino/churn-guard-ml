import hashlib
import json
import logging
from pathlib import Path

import pandas as pd

from churn_ml.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    ID_COLUMN,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    REPORTS_DIR,
    TARGET_COLUMN,
)
from churn_ml.data.extract import extract_raw_data

logger = logging.getLogger(__name__)

def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Carrega o dataset bruto Telco Customer Churn a partir de um CSV."""
    return pd.read_csv(path)

def clean_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica limpeza, conversão de tipos e padronização do alvo na base Telco.

    Racional de tratamento:
    - Remove customerID por ser identificador único sem poder preditivo.
    - Converte TotalCharges para float e descarta os 11 registros em branco (tenure == 0),
      pois são clientes sem primeiro ciclo de fatura fechado (0,15% da base).
    - Padroniza strings categóricas removendo espaços laterais.
    - Converte a variável alvo Churn para binário (Yes/Sim=1, No/Não=0).
    """
    cleaned = df.copy()

    # 1. Remove identificador único
    cleaned = cleaned.drop(columns=[ID_COLUMN], errors="ignore")

    # 2. Converte TotalCharges e descarta os registros sem histórico de cobrança
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned = cleaned.dropna(subset=["TotalCharges"])

    # 3. Padroniza espaços em colunas categóricas
    for col in CATEGORICAL_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip()

    # 4. Converte o alvo para binário (0 = Não Cancelou, 1 = Cancelou)
    if TARGET_COLUMN in cleaned.columns:
        cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].map({"Yes": 1, "No": 0})

    return cleaned.reset_index(drop=True)

def validate_processed_data(df: pd.DataFrame) -> None:
    """Valida schema, ausência de nulos e valores válidos do alvo."""
    expected_columns = set(ALL_FEATURES + [TARGET_COLUMN])
    missing_columns = expected_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Colunas obrigatórias ausentes: {sorted(missing_columns)}")

    if df.isna().sum().sum() > 0:
        raise ValueError("O dataset processado ainda contém valores nulos.")

    target_values = set(df[TARGET_COLUMN].unique())
    if not target_values.issubset({0, 1}):
        raise ValueError(f"Valores inválidos na coluna alvo {TARGET_COLUMN}: {target_values}")

def save_processed_data(df: pd.DataFrame, path: Path = PROCESSED_DATA_PATH) -> Path:
    """Persiste o dataset limpo em formato Parquet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def save_data_manifest(
    raw_rows: int,
    processed_df: pd.DataFrame,
    processed_path: Path,
    manifest_path: Path = REPORTS_DIR / "data_manifest.json",
) -> Path:
    """Gera manifesto JSON com estatísticas e hash SHA-256 do dataset processado."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    sha256_hash = hashlib.sha256(processed_path.read_bytes()).hexdigest()

    churn_counts = processed_df[TARGET_COLUMN].value_counts().to_dict()
    manifest = {
        "dataset_id": "telco-churn-v1",
        "raw_rows": raw_rows,
        "processed_rows": len(processed_df),
        "removed_rows": raw_rows - len(processed_df),
        "churn_distribution": {str(k): int(v) for k, v in churn_counts.items()},
        "processed_file": str(processed_path.relative_to(processed_path.parents[2])),
        "processed_sha256": sha256_hash,
    }

    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest_path

def run_data_pipeline() -> Path:
    """Executa a pipeline completa de extração, limpeza, validação e carga."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    logger.info("[Step-1] Extraindo e carregando dados brutos")
    raw_path = extract_raw_data()
    raw_df = load_raw_data(raw_path)
    logger.info("Total de registros brutos: %d", len(raw_df))

    logger.info("[Step-2] Limpando e padronizando o dataset")
    clean_df = clean_telco_data(raw_df)
    logger.info(
        "Total de registros após limpeza: %d (removidos: %d)",
        len(clean_df),
        len(raw_df) - len(clean_df),
    )

    logger.info("[Step-3] Validando schema e salvando em Parquet")
    validate_processed_data(clean_df)
    output_path = save_processed_data(clean_df)
    logger.info("Dataset processado salvo em: %s", output_path)

    logger.info("[Step-4] Gerando manifesto de dados")
    manifest_path = save_data_manifest(len(raw_df), clean_df, output_path)
    logger.info("Manifesto salvo em: %s", manifest_path)

    return output_path


if __name__ == "__main__":
    run_data_pipeline()