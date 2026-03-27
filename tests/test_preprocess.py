import numpy as np
from src.data_preprocessing import (
    build_cleaned_dataset,
    prepare_experiment_bundles,
)


def test_cleaned_pipeline_replaces_invalid_zeros(sample_data):
    cleaned = build_cleaned_dataset(sample_data, strategy="median")
    assert not cleaned[["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]].isna().any().any()
    assert not np.any(cleaned[["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]] == 0)


def test_prepare_experiment_bundles_has_four_configurations(sample_data, tmp_path):
    data_path = tmp_path / "diabetes.csv"
    sample_data.to_csv(data_path, index=False)
    bundles = prepare_experiment_bundles(str(data_path))
    assert set(bundles.keys()) == {"raw_unscaled", "raw_scaled", "cleaned_unscaled", "cleaned_scaled"}
    assert bundles["raw_scaled"].scaled is True
    assert bundles["cleaned_unscaled"].data_type == "cleaned"