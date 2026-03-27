from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


TARGET_COLUMN = "Outcome"
INVALID_ZERO_COLUMNS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


@dataclass
class SplitBundle:
    """Container for a train/test split with metadata."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_names: list[str]
    data_type: str
    scaled: bool


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load the diabetes dataset from disk."""
    return pd.read_csv(csv_path)


def build_raw_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return the untouched dataset variant.

    Pipeline A uses the original values as provided by the source file.
    """
    return df.copy()


def mask_invalid_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """Replace biologically implausible zeros with NaN (imputation is separate)."""
    cleaned = df.copy()
    cleaned[INVALID_ZERO_COLUMNS] = cleaned[INVALID_ZERO_COLUMNS].replace(0, np.nan)
    return cleaned


def impute_invalid_columns_from_train(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    strategy: str = "median",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fit median (or other) imputation on training rows only, then transform test."""
    imputer = SimpleImputer(strategy=strategy)
    cols = INVALID_ZERO_COLUMNS
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[cols] = imputer.fit_transform(X_train[cols])
    X_test[cols] = imputer.transform(X_test[cols])
    return X_train, X_test


def build_cleaned_dataset(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    """
    Build the cleaned dataset variant (full-data imputation).

    Used for one-shot exports (e.g. final deployment fit on all rows). For
    train/test experiments use ``prepare_experiment_bundles`` so imputation is
    fit only on training folds.
    """
    cleaned = mask_invalid_zeros(df)
    imputer = SimpleImputer(strategy=strategy)
    cleaned[INVALID_ZERO_COLUMNS] = imputer.fit_transform(cleaned[INVALID_ZERO_COLUMNS])
    return cleaned


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split predictors and target labels."""
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return X, y


def train_test_bundle(
    X: pd.DataFrame,
    y: pd.Series,
    data_type: str,
    scaled: bool = False,
    test_size: float = 0.2,
    random_state: int = 42,
) -> SplitBundle:
    """Create train/test partitions and optional standard scaling."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    if scaled:
        scaler = StandardScaler()
        X_train = pd.DataFrame(
            scaler.fit_transform(X_train), columns=X.columns, index=X_train.index
        )
        X_test = pd.DataFrame(
            scaler.transform(X_test), columns=X.columns, index=X_test.index
        )

    return SplitBundle(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=list(X.columns),
        data_type=data_type,
        scaled=scaled,
    )


def train_test_bundle_cleaned(
    X: pd.DataFrame,
    y: pd.Series,
    data_type: str,
    scaled: bool = False,
    test_size: float = 0.2,
    random_state: int = 42,
    imputation_strategy: str = "median",
) -> SplitBundle:
    """Train/test split with invalid-zero imputation fit only on training data."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    X_train, X_test = impute_invalid_columns_from_train(
        X_train, X_test, strategy=imputation_strategy
    )

    if scaled:
        scaler = StandardScaler()
        X_train = pd.DataFrame(
            scaler.fit_transform(X_train), columns=X.columns, index=X_train.index
        )
        X_test = pd.DataFrame(
            scaler.transform(X_test), columns=X.columns, index=X_test.index
        )

    return SplitBundle(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=list(X.columns),
        data_type=data_type,
        scaled=scaled,
    )


def prepare_experiment_bundles(
    csv_path: str,
    imputation_strategy: str = "median",
) -> Dict[str, SplitBundle]:
    """
    Prepare four bundles for comparative experiments:
    raw/unscaled, raw/scaled, cleaned/unscaled, cleaned/scaled.
    """
    df = load_dataset(csv_path)
    raw_df = build_raw_dataset(df)
    masked_df = mask_invalid_zeros(df)

    X_raw, y_raw = split_features_target(raw_df)
    X_clean, y_clean = split_features_target(masked_df)

    return {
        "raw_unscaled": train_test_bundle(X_raw, y_raw, data_type="raw", scaled=False),
        "raw_scaled": train_test_bundle(X_raw, y_raw, data_type="raw", scaled=True),
        "cleaned_unscaled": train_test_bundle_cleaned(
            X_clean,
            y_clean,
            data_type="cleaned",
            scaled=False,
            imputation_strategy=imputation_strategy,
        ),
        "cleaned_scaled": train_test_bundle_cleaned(
            X_clean,
            y_clean,
            data_type="cleaned",
            scaled=True,
            imputation_strategy=imputation_strategy,
        ),
    }
