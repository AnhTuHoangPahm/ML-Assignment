from dataclasses import dataclass

import pandas as pd

from ml_challenge.data.validator import validate_dataframes
from ml_challenge.features.engineering import add_features

TARGET_COLUMN = "is_fraud"
ID_COLUMN = "id"

@dataclass
class ProcessedData:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    test_ids: pd.Series
    feature_names: list[str]
    missing_summary: dict[str, int]


def process_data(df_train: pd.DataFrame, df_test: pd.DataFrame) -> ProcessedData:
    """Step 3 only: preserve values, apply feature engineering, validate, and report missingness.
    No imputation, row removal, clipping, scaling, encoding, or fitting occurs here.
    """
    validate_dataframes(df_train, df_test)

    y_train = df_train[TARGET_COLUMN].copy()
    test_ids = df_test[ID_COLUMN].copy()
    X_train = df_train.drop(columns=[TARGET_COLUMN, ID_COLUMN]).copy()
    X_test = df_test.drop(columns=[ID_COLUMN]).copy()

    # Feature engineering may add columns, but must not mutate input frames.
    X_train = add_features(X_train)
    X_test = add_features(X_test)

    if not isinstance(X_train, pd.DataFrame) or not isinstance(X_test, pd.DataFrame):
        raise TypeError("add_features() must return pandas DataFrames.")
    if X_train.columns.tolist() != X_test.columns.tolist():
        raise ValueError("Train/test feature mismatch after feature engineering.")
    if X_train.empty or X_test.empty:
        raise ValueError("Feature engineering returned an empty feature matrix.")

    missing_summary = {
        "train_missing_cells": int(X_train.isna().sum().sum()),
        "test_missing_cells": int(X_test.isna().sum().sum()),
        "train_columns_with_missing": int(X_train.isna().any().sum()),
        "test_columns_with_missing": int(X_test.isna().any().sum()),
    }

    return ProcessedData(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        test_ids=test_ids,
        feature_names=X_train.columns.tolist(),
        missing_summary=missing_summary,
    )