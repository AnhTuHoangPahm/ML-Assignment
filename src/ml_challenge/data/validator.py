import pandas as pd

TARGET_COLUMN = "is_fraud"
ID_COLUMN = "id"

def validate_dataframes(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Validate train/test datasets before processing."""

    # 1. Empty dataset
    if train_df.empty:
        raise ValueError("Training dataset is empty.")

    if test_df.empty:
        raise ValueError("Test dataset is empty.")

    # 2. Required columns
    if TARGET_COLUMN not in train_df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    if ID_COLUMN not in train_df.columns or ID_COLUMN not in test_df.columns:
        raise ValueError(f"Missing ID column: {ID_COLUMN}")

    # 3. Target validation
    if train_df[TARGET_COLUMN].isna().any():
        raise ValueError("Target contains missing values.")

    unique_target_values = set(train_df[TARGET_COLUMN].unique())

    if not unique_target_values.issubset({0, 1}):
        raise ValueError(
            f"Target must be binary (0, 1). Found: {unique_target_values}"
        )

    # 4. ID validation
    if train_df[ID_COLUMN].isna().any() or test_df[ID_COLUMN].isna().any():
        raise ValueError("ID contains missing values.")

    if train_df[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate IDs found in training data.")

    if test_df[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate IDs found in test data.")

    # 5. Train/test feature schema
    train_features = set(train_df.columns) - {TARGET_COLUMN}
    test_features = set(test_df.columns)

    if train_features != test_features:
        missing_in_test = train_features - test_features
        extra_in_test = test_features - train_features

        raise ValueError(
            "Train/Test schema mismatch.\n"
            f"Missing in test: {missing_in_test}\n"
            f"Extra in test: {extra_in_test}"
        )

    # 6. Train/Test ID overlap
    overlapping_ids = set(train_df[ID_COLUMN]) & set(test_df[ID_COLUMN])

    if overlapping_ids:
        raise ValueError(
            f"Train/Test ID overlap detected: {len(overlapping_ids)} IDs"
        )

    print("Data validation passed.")