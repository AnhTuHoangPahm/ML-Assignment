import pandas as pd

from ml_challenge.features.engineering import add_features

def test_add_features_creates_expected_columns(sample_train):
    X = sample_train.drop(columns=["id", "is_fraud"])

    result = add_features(X)

    expected_features = [
        "red_flag_count",
        "amount_balance_ratio",
        "txn_rate_24h",
        "risk_velocity_interaction",
        "risk_flag_interaction",
    ]

    for feature in expected_features:
        assert feature in result.columns


def test_add_features_preserves_original_columns(sample_train):
    X = sample_train.drop(columns=["id", "is_fraud"])

    result = add_features(X)

    for column in X.columns:
        assert column in result.columns


def test_red_flag_count(sample_train):
    X = sample_train.drop(columns=["id", "is_fraud"])

    result = add_features(X)

    flag_columns = [
        "is_foreign_transaction",
        "is_new_merchant",
        "used_vpn",
        "ip_country_mismatch",
        "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt"
    ]

    expected = X[flag_columns].sum(axis=1).astype("int64")
    expected.name = "red_flag_count"

    pd.testing.assert_series_equal(
        result["red_flag_count"],
        expected
    )


def test_amount_balance_ratio(sample_train):
    X = sample_train.drop(columns=["id", "is_fraud"])

    result = add_features(X)

    expected = X["amount_usd"] / (
        X["account_balance_usd"] + 1e-6
    )

    assert result["amount_balance_ratio"].equals(expected)


def test_txn_rate_24h(sample_train):
    X = sample_train.drop(columns=["id", "is_fraud"])

    result = add_features(X)

    expected = X["txn_count_last_24h"] / (
        X["hours_since_last_txn"] + 1e-6
    )

    assert result["txn_rate_24h"].equals(expected)


def test_risk_velocity_interaction(sample_train):
    X = sample_train.drop(columns=["id", "is_fraud"])

    result = add_features(X)

    expected = (
        X["merchant_risk_score"] * X["velocity_score"]
    )

    assert result["risk_velocity_interaction"].equals(expected)


def test_risk_flag_interaction(sample_train):
    X = sample_train.drop(columns=["id", "is_fraud"])

    result = add_features(X)

    expected = (
        X["merchant_risk_score"] * result["red_flag_count"]
    )

    assert result["risk_flag_interaction"].equals(expected)


def test_add_features_does_not_mutate_input(sample_train):
    X = sample_train.drop(columns=["id", "is_fraud"])
    original = X.copy(deep=True)

    add_features(X)

    pd.testing.assert_frame_equal(X, original)