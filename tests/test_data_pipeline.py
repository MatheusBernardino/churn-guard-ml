import pandas as pd
import pytest

from churn_ml.config import ALL_FEATURES, ID_COLUMN, TARGET_COLUMN
from churn_ml.data.pipeline import clean_telco_data, validate_processed_data


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "customerID": "0001-A",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "One year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 55.5,
                "TotalCharges": "666.0",
                "Churn": "No",
            },
            {
                "customerID": "0002-B",
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 2,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": " Month-to-month ",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 95.0,
                "TotalCharges": "190.0",
                "Churn": "Yes",
            },
            {
                "customerID": "0003-C",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 20.0,
                "TotalCharges": " ",
                "Churn": "No",
            },
        ]
    )


def test_clean_telco_data_removes_id_blank_charges_and_maps_target():
    raw_df = _sample_raw_df()
    clean_df = clean_telco_data(raw_df)

    assert ID_COLUMN not in clean_df.columns
    assert len(clean_df) == 2
    assert clean_df["TotalCharges"].dtype.kind == "f"
    assert set(clean_df[TARGET_COLUMN].tolist()) == {0, 1}
    assert clean_df.loc[1, "Contract"] == "Month-to-month"
    validate_processed_data(clean_df)


def test_validate_processed_data_rejects_missing_columns():
    df_incompleto = pd.DataFrame({col: [0] for col in ALL_FEATURES[:3]})
    with pytest.raises(ValueError, match="Colunas obrigatórias ausentes"):
        validate_processed_data(df_incompleto)
