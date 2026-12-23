import pandas as pd
import pytest

from src.features import build_features, FEATURE_COLUMNS
from src.data import chronological_split


def sample_frame():
    return pd.DataFrame({
        "step": [1, 25, 49],
        "type": ["PAYMENT", "TRANSFER", "CASH_OUT"],
        "amount": [10.0, 100.0, 50.0],
        "oldbalanceOrg": [100.0, 100.0, 0.0],
        "oldbalanceDest": [0.0, 25.0, 10.0],
        "newbalanceOrig": [90.0, 0.0, 0.0],
        "newbalanceDest": [10.0, 125.0, 60.0],
        "isFlaggedFraud": [0, 0, 0],
        "isFraud": [0, 1, 0],
    })


def test_feature_contract_excludes_post_transaction_fields():
    x = build_features(sample_frame())
    assert list(x.columns) == FEATURE_COLUMNS
    assert "newbalanceOrig" not in x.columns
    assert "newbalanceDest" not in x.columns
    assert "isFlaggedFraud" not in x.columns


def test_time_features_and_safe_ratio():
    x = build_features(sample_frame())
    assert x.loc[0, "hour_of_day"] == 1
    assert x.loc[1, "hour_of_day"] == 1
    assert x.loc[2, "origin_balance_is_zero"] == 1
    assert pd.isna(x.loc[2, "amount_to_origin_balance"])


def test_missing_required_column_raises():
    with pytest.raises(ValueError):
        build_features(sample_frame().drop(columns=["amount"]))


def test_chronological_split_preserves_order():
    df = sample_frame()
    train, val, test = chronological_split(df, 1/3, 1/3)
    assert train["step"].max() < val["step"].min()
    assert val["step"].max() < test["step"].min()
