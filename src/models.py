from __future__ import annotations

from typing import Dict

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


def build_models(random_state: int = 42) -> Dict[str, object]:
    """Return a consistent set of candidate classifiers."""
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            C=0.35,
            penalty="l2",
            solver="lbfgs",
            class_weight="balanced",
            random_state=random_state,
        ),
        "KNN": KNeighborsClassifier(n_neighbors=11, weights="distance"),
        "SVM": SVC(
            probability=True,
            kernel="rbf",
            C=0.65,
            gamma="scale",
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced",
            n_estimators=280,
            max_depth=3,
            min_samples_leaf=22,
            min_samples_split=40,
            max_features=0.35,
            min_impurity_decrease=0.0012,
            max_samples=0.82,
            random_state=random_state,
        ),
    }

    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError(
            "XGBoost is required for this project. Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    models["XGBoost"] = XGBClassifier(
        n_estimators=180,
        max_depth=2,
        learning_rate=0.06,
        subsample=0.72,
        colsample_bytree=0.65,
        reg_lambda=2.5,
        reg_alpha=0.35,
        min_child_weight=6,
        gamma=0.25,
        eval_metric="logloss",
        random_state=random_state,
    )
    return models
