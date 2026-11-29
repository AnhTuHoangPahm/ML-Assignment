import pandas as pd
import pytest

@pytest.fixture
def sample_train():
    return pd.DataFrame({
        "id": [1, 2, 3, 4],
        "amount_usd": [100.0, 500.0, 50.0, 800.0],
        "hours_since_last_txn": [2.0, 1.0, 5.0, 0.5],
        "txn_count_last_24h": [2, 5, 1, 8],
        "distance_from_home_km": [20, 30, 40, 50],
        "card_age_months": [20, 40, 48, 35],
        "customer_age": [25, 48, 36, 55],
        "account_balance_usd": [1000.0, 2000.0, 500.0, 3000.0],
        "cvv_retry_count": [0, 0, 0, 1],
        "velocity_score": [0.3, 0.8, 0.2, 0.9],
        "time_of_day_hour": [7, 12, 8, 19],
        "day_of_week": [1, 6, 3, 6],
        "merchant_risk_score": [0.2, 0.9, 0.1, 0.8],
        "prior_disputes": [0, 0, 1, 0],
        "merchant_category": ["electronics", "travel", "food", "electronics"],
        "card_type": ["Mastercard", "Visa", "Mastercard", "Mastercard"],
        "auth_method": ["OTP", "PIN", "3D Secure", "OTP"],
        "channel": ["POS", "POS", "Online", "Contactless"],
        "device_type": ["mobile", "desktop", "mobile", "tablet"],
        "is_foreign_transaction": [False, True, False, True],
        "is_new_merchant": [False, True, False, True],
        "used_vpn": [False, True, False, False],
        "ip_country_mismatch": [False, True, False, True],
        "billing_shipping_mismatch": [False, False, False, True],
        "is_ai_generated_scam_attempt": [False, True, False, False],
        "is_fraud": [False, True, False, True],
    })


@pytest.fixture
def sample_test(sample_train):
    test = sample_train.drop(columns="is_fraud").copy()

    # IDs phải không overlap với train
    test["id"] = [101, 102, 103, 104]

    return test
