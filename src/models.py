from __future__ import annotations

from typing import Dict

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


def build_models(random_state: int = 42) -> Dict[str, object]:
    """Return a consistent set of candidate classifiers."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500, random_state=random_state),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "SVM": SVC(probability=True, kernel="rbf", C=1.0, gamma="scale", random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=5,
            min_samples_split=12,
            max_features="sqrt",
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
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        reg_alpha=0.1,
        min_child_weight=3,
        gamma=0.1,
        eval_metric="logloss",
        random_state=random_state,
    )
    return models
