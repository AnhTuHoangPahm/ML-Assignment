"""Pipeline - Data phase orchestator"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ml_challenge.config import (
    DEFAULT_RANDOM_SEED,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
)
from ml_challenge.data.cache import (
    build_fingerprint,
    load_cache,
    save_cache,
)
from ml_challenge.data.loader import load_data
from ml_challenge.data.processing import process_data
from ml_challenge.data.splitter import split_indices


@dataclass
class Dataset:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_valid: pd.DataFrame
    y_valid: pd.Series
    X_test: pd.DataFrame
    test_ids: pd.Series
    feature_names: list[str]
    metadata: dict


def get_dataset(
    train_path: str | Path = RAW_DATA_DIR / "train.csv",
    test_path: str | Path = RAW_DATA_DIR / "test.csv",
    cache_dir: str | Path = PROCESSED_DATA_DIR,
    validation_size: float = 0.2,
    random_seed: int = DEFAULT_RANDOM_SEED,
    force_rebuild: bool = False,
) -> Dataset:

    train_path = Path(train_path)
    test_path = Path(test_path)
    cache_dir = Path(cache_dir)

    fingerprint = build_fingerprint(
        train_path=train_path,
        test_path=test_path,
        validation_size=validation_size,
        random_seed=random_seed,
    )

    # Load cache if valid
    if not force_rebuild:
        cached = load_cache(cache_dir, fingerprint)

        if cached is not None:
            data, metadata = cached

            return Dataset(
                **data,
                feature_names=metadata["feature_names"],
                metadata=metadata,
            )

    # Load raw data
    df_train, df_test = load_data(train_path, test_path)

    # Processing and feature engineering
    processed = process_data(df_train, df_test)

    # Split train / validation
    indices = split_indices(
        y=processed.y_train,
        validation_size=validation_size,
        random_seed=random_seed,
    )

    X_train = processed.X_train.iloc[indices.train_idx].reset_index(drop=True)
    X_valid = processed.X_train.iloc[indices.valid_idx].reset_index(drop=True)

    y_train = processed.y_train.iloc[indices.train_idx].reset_index(drop=True)
    y_valid = processed.y_train.iloc[indices.valid_idx].reset_index(drop=True)

    X_test = processed.X_test.reset_index(drop=True)
    test_ids = processed.test_ids.reset_index(drop=True)

    data = {
        "X_train": X_train,
        "X_valid": X_valid,
        "y_train": y_train,
        "y_valid": y_valid,
        "X_test": X_test,
        "test_ids": test_ids,
    }

    metadata = {
        "cache_version": 1,
        "fingerprint": fingerprint,
        "random_seed": random_seed,
        "validation_size": validation_size,
        "feature_names": processed.feature_names,
        "n_train": len(X_train),
        "n_valid": len(X_valid),
        "n_test": len(X_test),
        "n_features": len(processed.feature_names),
        "missing_summary": processed.missing_summary,
    }

    # Save cache
    save_cache(
        cache_dir=cache_dir,
        data=data,
        metadata=metadata,
    )

    return Dataset(
        **data,
        feature_names=processed.feature_names,
        metadata=metadata,
    )
