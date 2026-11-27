import pandas as pd
import pytest

import ml_challenge.data.processing as processing


def test_process_data_returns_processed_data(
    sample_train, sample_test
):
    result = processing.process_data(sample_train, sample_test)

    assert isinstance(result.X_train, pd.DataFrame)
    assert isinstance(result.X_test, pd.DataFrame)
    assert isinstance(result.y_train, pd.Series)
    assert isinstance(result.test_ids, pd.Series)


def test_process_data_removes_target_and_id(
    sample_train, sample_test
):
    result = processing.process_data(sample_train, sample_test)

    assert "is_fraud" not in result.X_train.columns
    assert "id" not in result.X_train.columns
    assert "id" not in result.X_test.columns


def test_process_data_preserves_target_and_test_ids(
    sample_train, sample_test
):
    result = processing.process_data(sample_train, sample_test)

    pd.testing.assert_series_equal(
        result.y_train,
        sample_train["is_fraud"],
    )

    pd.testing.assert_series_equal(
        result.test_ids,
        sample_test["id"],
    )


def test_process_data_feature_names(
    sample_train, sample_test
):
    result = processing.process_data(sample_train, sample_test)

    assert result.feature_names == result.X_train.columns.tolist()
    assert result.X_train.columns.tolist() == result.X_test.columns.tolist()


def test_process_data_creates_engineered_features(
    sample_train, sample_test
):
    result = processing.process_data(sample_train, sample_test)

    expected_features = {
        "red_flag_count",
        "amount_balance_ratio",
        "txn_rate_24h",
        "risk_velocity_interaction",
        "risk_flag_interaction",
    }

    assert expected_features.issubset(set(result.feature_names))


def test_process_data_missing_summary(
    sample_train, sample_test
):
    result = processing.process_data(sample_train, sample_test)

    assert set(result.missing_summary.keys()) == {
        "train_missing_cells",
        "test_missing_cells",
        "train_columns_with_missing",
        "test_columns_with_missing",
    }

    assert all(
        isinstance(value, int)
        for value in result.missing_summary.values()
    )


def test_process_data_does_not_mutate_inputs(
    sample_train, sample_test
):
    train_original = sample_train.copy(deep=True)
    test_original = sample_test.copy(deep=True)

    processing.process_data(sample_train, sample_test)

    pd.testing.assert_frame_equal(sample_train, train_original)
    pd.testing.assert_frame_equal(sample_test, test_original)


def test_process_data_fails_if_validation_false(
    sample_train, sample_test, monkeypatch
):
    monkeypatch.setattr(
        processing,
        "validate_dataframes",
        lambda train, test: False,
    )

    with pytest.raises(ValueError):
        processing.process_data(sample_train, sample_test)