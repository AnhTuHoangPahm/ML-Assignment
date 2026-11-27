import numpy as np
import pandas as pd

from ml_challenge.data.preprocessing import build_preprocessor


def test_preprocessor_builds():
    X = pd.DataFrame({
        "amount": [10.0, 20.0, 30.0],
        "category": ["A", "B", "A"],
        "flag": [True, False, True],
    })

    preprocessor = build_preprocessor(X)

    assert preprocessor is not None


def test_preprocessor_fit_transform():
    X = pd.DataFrame({
        "amount": [10.0, 20.0, 30.0],
        "category": ["A", "B", "A"],
        "flag": [True, False, True],
    })

    preprocessor = build_preprocessor(X)

    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] >= 1


def test_preprocessor_handles_unknown_category():
    X_train = pd.DataFrame({
        "amount": [10.0, 20.0, 30.0],
        "category": ["A", "B", "A"],
    })

    X_test = pd.DataFrame({
        "amount": [40.0],
        "category": ["UNKNOWN_CATEGORY"],
    })

    preprocessor = build_preprocessor(X_train)
    preprocessor.fit(X_train)

    transformed = preprocessor.transform(X_test)

    assert transformed.shape[0] == 1
    assert np.isfinite(transformed.toarray()).all() if hasattr(
        transformed, "toarray"
    ) else np.isfinite(transformed).all()


def test_preprocessor_numeric_scaling():
    X = pd.DataFrame({
        "amount": [10.0, 20.0, 30.0],
    })

    preprocessor = build_preprocessor(X)
    transformed = preprocessor.fit_transform(X)

    assert np.isclose(transformed.mean(), 0.0)
    assert np.isclose(transformed.std(), 1.0)


def test_preprocessor_boolean_feature():
    X = pd.DataFrame({
        "flag": pd.Series([True, False, True, False], dtype=bool),
    })

    preprocessor = build_preprocessor(X)
    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == 4