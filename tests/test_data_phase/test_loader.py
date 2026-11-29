import pandas as pd
import pytest

from ml_challenge.data.loader import (
    load_train_data,
    load_test_data,
    load_data,
)


def test_load_train_data(tmp_path):
    path = tmp_path / "train.csv"

    expected = pd.DataFrame({
        "id": [1, 2],
        "is_fraud": [0, 1],
    })
    expected.to_csv(path, index=False)

    actual = load_train_data(path)

    pd.testing.assert_frame_equal(actual, expected)


def test_load_test_data(tmp_path):
    path = tmp_path / "test.csv"

    expected = pd.DataFrame({
        "id": [3, 4],
    })
    expected.to_csv(path, index=False)

    actual = load_test_data(path)

    pd.testing.assert_frame_equal(actual, expected)


def test_load_data(tmp_path):
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    pd.DataFrame({
        "id": [1, 2],
        "is_fraud": [0, 1],
    }).to_csv(train_path, index=False)

    pd.DataFrame({
        "id": [3, 4],
    }).to_csv(test_path, index=False)

    train, test = load_data(train_path, test_path)

    assert len(train) == 2
    assert len(test) == 2


def test_load_train_missing_file(tmp_path):
    path = tmp_path / "missing_train.csv"

    with pytest.raises(FileNotFoundError):
        load_train_data(path)


def test_load_test_missing_file(tmp_path):
    path = tmp_path / "missing_test.csv"

    with pytest.raises(FileNotFoundError):
        load_test_data(path)
