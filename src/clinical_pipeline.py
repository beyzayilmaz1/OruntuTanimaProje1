"""Deployment pipeline: regularized RF + probability calibration."""

from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _base_random_forest(random_state: int) -> RandomForestClassifier:
    """
    Genelleme odakli RF: sig agaclar, buyuk yapraklar, bootstrap alt-ornekleme (max_samples),
    coklu agac ile varyans azaltma. Kucuk tabular veride asiri uyma riskini dusurur.
    """
    return RandomForestClassifier(
        class_weight="balanced",
        n_estimators=280,
        max_depth=3,
        min_samples_leaf=22,
        min_samples_split=40,
        max_features=0.35,
        min_impurity_decrease=0.0012,
        max_samples=0.82,
        random_state=random_state,
    )


def build_clinical_pipeline(random_state: int = 42, calibrate: bool = True) -> Pipeline:
    """
    End-to-end clinical risk pipeline.

    - RandomForest is regularized for small tabular data.
    - Optional Platt scaling (sigmoid) on out-of-fold scores so ``predict_proba``
      tracks observed event rates more closely (better "expected" risk).
    """
    rf = _base_random_forest(random_state)
    clf = (
        CalibratedClassifierCV(
            estimator=rf,
            method="sigmoid",
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state),
        )
        if calibrate
        else rf
    )
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", clf),
        ]
    )
