import hashlib
import json
from pathlib import Path

import pandas as pd

CACHE_VERSION = 1

CACHE_FILES = {
    "X_train": "X_train.parquet",
    "X_valid": "X_valid.parquet",
    "y_train": "y_train.parquet",
    "y_valid": "y_valid.parquet",
    "X_test": "X_test.parquet",
    "test_ids": "test_ids.parquet",
}


def build_fingerprint(
    train_path: str | Path,
    test_path: str | Path,
    validation_size: float,
    random_seed: int,
) -> str:
    hasher = hashlib.sha256()

    for path in (train_path, test_path):
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(path)

        hasher.update(path.read_bytes())

    config = {
        "cache_version": CACHE_VERSION,
        "validation_size": validation_size,
        "random_seed": random_seed,
    }

    hasher.update(json.dumps(config, sort_keys=True).encode())

    return hasher.hexdigest()


def cache_exists(cache_dir: str | Path) -> bool:
    cache_dir = Path(cache_dir)

    return all(
        (cache_dir / filename).exists()
        for filename in CACHE_FILES.values()
    ) and (cache_dir / "metadata.json").exists()


def load_cache(
    cache_dir: str | Path,
    fingerprint: str,
):
    cache_dir = Path(cache_dir)

    if not cache_exists(cache_dir):
        return None

    metadata_path = cache_dir / "metadata.json"

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    if metadata.get("fingerprint") != fingerprint:
        return None

    data = {}

    for key, filename in CACHE_FILES.items():
        df = pd.read_parquet(cache_dir / filename)

        if key in {"y_train", "y_valid", "test_ids"}:
            if df.shape[1] != 1:
                return None
            data[key] = df.iloc[:, 0]
        else:
            data[key] = df

    return data, metadata


def save_cache(
    cache_dir: str | Path,
    data: dict,
    metadata: dict,
) -> None:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    for key, filename in CACHE_FILES.items():
        value = data[key]

        if isinstance(value, pd.Series):
            value = value.to_frame(name=value.name or key)

        value.to_parquet(cache_dir / filename, index=False)

    metadata_path = cache_dir / "metadata.json"
    temp_path = cache_dir / "metadata.tmp"

    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    temp_path.replace(metadata_path)
