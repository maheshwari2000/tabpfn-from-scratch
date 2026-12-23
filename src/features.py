"""Feature contract for transaction-time fraud scoring."""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_FEATURE_INPUTS = {
    "step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"
}

# Explicit allow-list: do not add post-transaction balances or pre-existing fraud flags.
FEATURE_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "hour_of_day",
    "day_index",
    "amount_to_origin_balance",
    "origin_balance_is_zero",
    "destination_balance_is_zero",
]


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create features using fields available before/at transaction authorization."""
    missing = REQUIRED_FEATURE_INPUTS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    x = frame.copy()
    step = pd.to_numeric(x["step"], errors="coerce")
    amount = pd.to_numeric(x["amount"], errors="coerce")
    origin = pd.to_numeric(x["oldbalanceOrg"], errors="coerce")
    destination = pd.to_numeric(x["oldbalanceDest"], errors="coerce")

    features = pd.DataFrame(index=x.index)
    features["step"] = step
    features["type"] = x["type"].astype("string").fillna("UNKNOWN").astype(str)
    features["amount"] = amount
    features["oldbalanceOrg"] = origin
    features["oldbalanceDest"] = destination
    features["hour_of_day"] = step.mod(24)
    features["day_index"] = np.floor((step - 1) / 24)
    features["amount_to_origin_balance"] = amount / origin.replace(0, np.nan)
    features["amount_to_origin_balance"] = (
        features["amount_to_origin_balance"].replace([np.inf, -np.inf], np.nan)
    )
    features["origin_balance_is_zero"] = origin.eq(0).astype("int8")
    features["destination_balance_is_zero"] = destination.eq(0).astype("int8")
    return features[FEATURE_COLUMNS]
