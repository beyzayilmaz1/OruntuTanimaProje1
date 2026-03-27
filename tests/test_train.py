from src.models import build_models


def test_build_models_contains_required_estimators():
    models = build_models(random_state=42)
    assert "Logistic Regression" in models
    assert "KNN" in models
    assert "SVM" in models
    assert "Random Forest" in models
    assert "XGBoost" in models


def test_all_models_support_predict_proba():
    models = build_models(random_state=42)
    for model in models.values():
        assert hasattr(model, "predict_proba")