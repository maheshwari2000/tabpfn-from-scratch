"""Dataset loading and chronological splitting."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

from .features import REQUIRED_FEATURE_INPUTS


def load_paysim(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Download PaySim from Kaggle and place it at this path."
        )
    df = pd.read_csv(path)
    missing = (REQUIRED_FEATURE_INPUTS | {"isFraud"}) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    df = df.dropna(subset=["step", "isFraud"]).copy()
    df["step"] = pd.to_numeric(df["step"], errors="coerce")
    df["isFraud"] = pd.to_numeric(df["isFraud"], errors="coerce").astype("int8")
    df = df.dropna(subset=["step"]).sort_values(["step"], kind="stable")
    return df.reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame, train_fraction: float = 0.60, validation_fraction: float = 0.20
):
    """Split by ordered rows; no future rows enter earlier partitions."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 < validation_fraction < 1 - train_fraction:
        raise ValueError("validation_fraction must be positive and leave a test partition")
    n = len(df)
    train_end = int(n * train_fraction)
    val_end = int(n * (train_fraction + validation_fraction))
    return (
        df.iloc[:train_end].copy(),
        df.iloc[train_end:val_end].copy(),
        df.iloc[val_end:].copy(),
    )
