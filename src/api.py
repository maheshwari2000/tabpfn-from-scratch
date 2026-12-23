"""Minimal FastAPI inference service."""
from __future__ import annotations

from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .features import build_features

ARTIFACT_PATH = Path("artifacts/model.joblib")
app = FastAPI(title="TabPFN RiskLab API", version="0.1.0")
bundle = None


class Transaction(BaseModel):
    step: float = Field(..., ge=0)
    type: str
    amount: float = Field(..., ge=0)
    oldbalanceOrg: float = Field(..., ge=0)
    oldbalanceDest: float = Field(..., ge=0)


@app.on_event("startup")
def load_model():
    global bundle
    if ARTIFACT_PATH.exists():
        bundle = joblib.load(ARTIFACT_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": bundle is not None}


@app.post("/score")
def score(transaction: Transaction):
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifact not found. Run src.train before starting the API.",
        )
    raw = pd.DataFrame([transaction.model_dump()])
    features = build_features(raw)
    estimator = bundle["estimator"]
    probability = float(estimator.predict_proba(features)[0, 1])
    threshold = float(bundle["threshold"])
    return {
        "fraud_probability": probability,
        "threshold": threshold,
        "decision": "REVIEW" if probability >= threshold else "ALLOW",
        "disclaimer": "Research/demo output; not a production payment decision.",
    }
