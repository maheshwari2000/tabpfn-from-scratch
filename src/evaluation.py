"""Metrics, validation threshold selection, and simple drift diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_score,
    recall_score, f1_score, confusion_matrix
)


def choose_threshold(y_true, probabilities) -> float:
    """Choose an F1-maximizing threshold on validation data only."""
    y = np.asarray(y_true)
    p = np.asarray(probabilities)
    candidates = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in candidates:
        pred = (p >= threshold).astype(int)
        score = f1_score(y, pred, zero_division=0)
        if score > best_f1:
            best_threshold, best_f1 = float(threshold), float(score)
    return best_threshold


def classification_metrics(y_true, probabilities, threshold: float) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(probabilities)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    result = {
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "threshold": float(threshold),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
    }
    # Operational metric: among the highest-risk 1% of transactions, what share of fraud is caught?
    k = max(1, int(np.ceil(0.01 * len(p))))
    top_idx = np.argpartition(p, -k)[-k:]
    result["top_1pct_recall"] = float(y[top_idx].sum() / max(1, y.sum()))
    result["top_1pct_alerts"] = int(k)
    return result


def population_stability_index(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Numeric PSI using reference quantile bins; small epsilon avoids log(0)."""
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(ref, bins=edges)[0] / len(ref)
    cur_pct = np.histogram(cur, bins=edges)[0] / len(cur)
    eps = 1e-6
    ref_pct = np.clip(ref_pct, eps, None)
    cur_pct = np.clip(cur_pct, eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
