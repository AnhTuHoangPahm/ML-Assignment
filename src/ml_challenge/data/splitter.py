from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split

from ml_challenge.config import DEFAULT_RANDOM_SEED


@dataclass
class SplitIndices:
    train_idx: np.ndarray
    valid_idx: np.ndarray


def split_indices(
    y,
    validation_size: float = 0.2,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> SplitIndices:
    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1.")

    indices = np.arange(len(y))

    train_idx, valid_idx = train_test_split(
        indices,
        test_size=validation_size,
        random_state=random_seed,
        stratify=y,
    )

    return SplitIndices(
        train_idx=train_idx,
        valid_idx=valid_idx,
    )