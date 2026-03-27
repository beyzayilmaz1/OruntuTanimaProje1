"""Stratified cross-validation metrics for honest performance estimates."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate


def compute_stratified_cv_metrics(
    pipeline: Any,
    X,
    y,
    cv: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Mean ± std on held-out folds (no leakage). Suitable for reporting expected
    discrimination and calibration-related scores on this dataset size.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    scoring = {
        "roc_auc": "roc_auc",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "neg_log_loss": "neg_log_loss",
        "neg_brier": "neg_brier_score",
    }
    out = cross_validate(
        clone(pipeline),
        X,
        y,
        cv=skf,
        scoring=scoring,
        n_jobs=-1,
    )

    def pack(test_key: str, flip_sign: bool = False) -> Dict[str, float]:
        scores = out[test_key].astype(float)
        if flip_sign:
            scores = -scores
        return {"mean": float(np.mean(scores)), "std": float(np.std(scores))}

    return {
        "cv_folds": cv,
        "random_state": random_state,
        "n_samples": int(len(y)),
        "metrics": {
            "roc_auc": pack("test_roc_auc"),
            "precision": pack("test_precision"),
            "recall": pack("test_recall"),
            "f1": pack("test_f1"),
            "log_loss": pack("test_neg_log_loss", flip_sign=True),
            "brier_score": pack("test_neg_brier", flip_sign=True),
        },
    }
