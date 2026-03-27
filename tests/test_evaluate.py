from pathlib import Path

from src.data_preprocessing import prepare_experiment_bundles
from src.evaluation import build_comparison_table, run_full_experiment, save_diagnostic_plots
from src.models import build_models


def test_full_experiment_returns_expected_columns(tmp_path):
    # Use real project data for an integration-style check.
    data_path = Path("data/diabetes.csv")
    bundles = prepare_experiment_bundles(str(data_path))
    models = build_models(random_state=42)
    results = run_full_experiment(models, bundles)
    table = build_comparison_table(results)
    assert {"Model", "Data Type", "Scaling", "Accuracy", "F1", "ROC-AUC"}.issubset(table.columns)


def test_plot_export_runs_without_error(tmp_path):
    data_path = Path("data/diabetes.csv")
    bundles = prepare_experiment_bundles(str(data_path))
    models = build_models(random_state=42)
    results = run_full_experiment(models, bundles).head(2)
    save_diagnostic_plots(results, bundles, output_dir=str(tmp_path))
    assert len(list(tmp_path.glob("*_cm.png"))) > 0
    assert len(list(tmp_path.glob("*_roc.png"))) > 0