from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.data_preprocessing import SplitBundle


def evaluate_single_model(model: object, bundle: SplitBundle, model_name: str) -> Dict[str, float]:
    """Train and score one model on one bundle."""
    model.fit(bundle.X_train, bundle.y_train)
    y_pred = model.predict(bundle.X_test)
    y_prob = model.predict_proba(bundle.X_test)[:, 1]
    y_prob_train = model.predict_proba(bundle.X_train)[:, 1]
    train_auc = roc_auc_score(bundle.y_train, y_prob_train)
    test_auc = roc_auc_score(bundle.y_test, y_prob)
    return {
        "Model": model_name,
        "Data Type": bundle.data_type,
        "Scaling": "Yes" if bundle.scaled else "No",
        "Accuracy": accuracy_score(bundle.y_test, y_pred),
        "Precision": precision_score(bundle.y_test, y_pred, zero_division=0),
        "Recall": recall_score(bundle.y_test, y_pred, zero_division=0),
        "F1": f1_score(bundle.y_test, y_pred, zero_division=0),
        "ROC-AUC": test_auc,
        "Train ROC-AUC": train_auc,
        "AUC gap (train-test)": train_auc - test_auc,
        "_y_pred": y_pred,
        "_y_prob": y_prob,
        "_model_obj": model,
    }


def run_full_experiment(models: Dict[str, object], bundles: Dict[str, SplitBundle]) -> pd.DataFrame:
    """Evaluate every model under every preprocessing configuration."""
    rows: List[Dict[str, float]] = []
    for bundle_name, bundle in bundles.items():
        for model_name, model in models.items():
            result = evaluate_single_model(model, bundle, model_name)
            result["_bundle_key"] = bundle_name
            rows.append(result)
    return pd.DataFrame(rows)


def build_comparison_table(results_df: pd.DataFrame) -> pd.DataFrame:
    """Create publication-friendly comparison table."""
    columns = [
        "Model",
        "Data Type",
        "Scaling",
        "Accuracy",
        "F1",
        "ROC-AUC",
        "Train ROC-AUC",
        "AUC gap (train-test)",
    ]
    view = results_df[columns].copy()
    for metric in ["Accuracy", "F1", "ROC-AUC", "Train ROC-AUC", "AUC gap (train-test)"]:
        view[metric] = view[metric].round(4)
    return view.sort_values(by=["Data Type", "Scaling", "ROC-AUC"], ascending=[True, True, False])


def plot_confusion_matrix(y_true, y_pred, title: str, save_path: Path) -> None:
    """Save confusion matrix plot."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def plot_roc_curve(y_true, y_prob, title: str, save_path: Path) -> None:
    """Save ROC curve plot."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_value = roc_auc_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, linewidth=2, label=f"AUC = {auc_value:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def save_diagnostic_plots(
    results_df: pd.DataFrame,
    bundles: Dict[str, SplitBundle],
    output_dir: str = "reports/figures",
) -> None:
    """Save confusion matrix and ROC curve for each experiment row."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for _, row in results_df.iterrows():
        file_tag = f"{row['Model'].replace(' ', '_').lower()}_{row['_bundle_key']}"
        y_true = bundles[row["_bundle_key"]].y_test
        plot_confusion_matrix(
            y_true,
            row["_y_pred"],
            title=f"Confusion Matrix - {row['Model']} ({row['_bundle_key']})",
            save_path=output / f"{file_tag}_cm.png",
        )
        plot_roc_curve(
            y_true,
            row["_y_prob"],
            title=f"ROC Curve - {row['Model']} ({row['_bundle_key']})",
            save_path=output / f"{file_tag}_roc.png",
        )


def plot_tree_feature_importance(model: object, feature_names: List[str], title: str, save_path: Path) -> None:
    """Plot feature importance for tree-based models."""
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
    plt.figure(figsize=(7, 5))
    sns.barplot(x=importances.values, y=importances.index, orient="h")
    plt.title(title)
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def run_shap_summary(model: object, X_background: pd.DataFrame, X_explain: pd.DataFrame, title: str, save_path: Path) -> None:
    """Generate SHAP summary plot for transparent feature-level interpretation."""
    import shap  # lazy: avoids import errors when SHAP/NumPy versions mismatch for non-SHAP workflows

    explainer = shap.Explainer(model, X_background)
    shap_values = explainer(X_explain)
    shap.plots.beeswarm(shap_values, max_display=10, show=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def explain_best_model(
    results_df: pd.DataFrame,
    bundles: Dict[str, SplitBundle],
    output_dir: str = "reports/figures",
) -> Tuple[pd.Series, str]:
    """
    Save feature importance and SHAP for the best tree model.

    We prioritize tree-based models because SHAP global explanations are stable and intuitive
    for Random Forest and XGBoost in this tabular medical task.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    tree_rows = results_df[results_df["Model"].isin(["Random Forest", "XGBoost"])]
    best_row = tree_rows.sort_values("ROC-AUC", ascending=False).iloc[0]
    model = best_row["_model_obj"]
    bundle = bundles[best_row["_bundle_key"]]

    plot_tree_feature_importance(
        model=model,
        feature_names=bundle.feature_names,
        title=f"Feature Importance - {best_row['Model']}",
        save_path=output / f"{best_row['Model'].replace(' ', '_').lower()}_importance.png",
    )

    run_shap_summary(
        model=model,
        X_background=bundle.X_train.sample(min(150, len(bundle.X_train)), random_state=42),
        X_explain=bundle.X_test.sample(min(150, len(bundle.X_test)), random_state=42),
        title=f"SHAP Summary - {best_row['Model']}",
        save_path=output / f"{best_row['Model'].replace(' ', '_').lower()}_shap_summary.png",
    )
    return best_row, best_row["_bundle_key"]
