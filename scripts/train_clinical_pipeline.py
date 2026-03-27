"""Fit and save the Streamlit deployment pipeline (regularized + calibrated RF)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402

from src.clinical_pipeline import build_clinical_pipeline  # noqa: E402
from src.cv_report import compute_stratified_cv_metrics  # noqa: E402
from src.data_preprocessing import build_cleaned_dataset, load_dataset, split_features_target  # noqa: E402


def main() -> None:
    data_path = ROOT / "data" / "diabetes.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = load_dataset(str(data_path))
    clean_df = build_cleaned_dataset(df)
    X, y = split_features_target(clean_df)

    rs = 42
    pipeline = build_clinical_pipeline(random_state=rs, calibrate=True)
    report = compute_stratified_cv_metrics(pipeline, X, y, cv=5, random_state=rs)
    report["note"] = (
        "Metrikler stratifiye 5-fold CV ortalamasi; olasiliklar sigmoid kalibrasyonu ile."
    )

    pipeline.fit(X, y)

    out_dir = ROOT / "diabetes-streamlit-app"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_dir / "clinical_diabetes_pipeline.pkl")
    joblib.dump(list(X.columns), out_dir / "feature_names.pkl")
    with open(out_dir / "validation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    m = report["metrics"]
    print(f"Saved pipeline and feature names to {out_dir}")
    print(
        f"CV ROC-AUC: {m['roc_auc']['mean']:.4f} ± {m['roc_auc']['std']:.4f} | "
        f"F1: {m['f1']['mean']:.4f} ± {m['f1']['std']:.4f}"
    )


if __name__ == "__main__":
    main()
