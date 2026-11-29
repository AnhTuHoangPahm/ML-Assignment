"""
Hard-coded seed averaging & ensemble:
3 XGB + 3 LGBM + 3 HGB + 3 CATB = 12 models, ensembled
"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

from ml_challenge.config import (
    DEFAULT_RANDOM_SEED,
    SUBMISSION_DIR,
)
from ml_challenge.data import get_dataset
from ml_challenge.modeling.models import build_pipeline


# =========================================================
# CONFIG
# =========================================================

# SEEDS = [42, 910, 2026, 238648219, 34785453] # range[0, 4294967295]
SEEDS = [42, 910, 2026]

XGB_WEIGHT = 0.4
LGBM_WEIGHT = 0.4
HGB_WEIGHT = 0.1
CATB_WEIGHT = 0.1

OUTPUT_DIR = SUBMISSION_DIR / "seed_ensemble"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# MODEL CONFIGS
# =========================================================

XGB_SPEC = {
    "name": "XGBClassifier",
    "class_path": "xgboost.XGBClassifier",
    "params": {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 5,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "random_state": 42,
        "n_jobs": -1,
        "eval_metric": "auc",
    },
}

LGBM_SPEC = {
    "name": "LGBMClassifier",
    "class_path": "lightgbm.LGBMClassifier",
    "params": {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": -1,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1,
    },
}

HGB_SPEC = {
    "name": "HistGradientBoostingClassifier",
    "params": {
        "learning_rate": 0.1,
        "max_iter": 200,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
        "random_state": 42,
    },
}

CATB_SPEC = {
    "name": "CatBoostClassifier",
    "class_path": "catboost.CatBoostClassifier",
    "params": {
        "iterations": 500,
        "learning_rate": 0.05,
        "depth": 6,
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "l2_leaf_reg": 3.0,
        "random_seed": 42,
        "verbose": 0,
        "allow_writing_files": False,
        "thread_count": -1,
    },
}


# =========================================================
# HELPERS
# =========================================================

def set_seed(model_spec, seed):
    """Clone model config and update its random seed."""
    spec = deepcopy(model_spec)
    params = spec["params"]

    # Handle different libraries' seed conventions
    seed_params = [
        "random_state",
        "random_seed",
        "seed",
    ]

    updated = False

    for key in seed_params:
        if key in params:
            params[key] = seed
            updated = True

    if not updated:
        params["random_state"] = seed

    return spec


def evaluate(y_true, predictions):
    return {
        "roc_auc": roc_auc_score(y_true, predictions),
        "pr_auc": average_precision_score(y_true, predictions),
    }


def train_seed_models(model_name, model_spec, seeds, dataset):
    valid_predictions = []
    test_predictions = []
    results = []

    for seed in seeds:
        spec = set_seed(model_spec, seed)

        print(f"\n{'=' * 60}")
        print(f"Training {model_name} | seed={seed}")
        print("=" * 60)

        pipeline = build_pipeline(
            model_spec=spec,
            X_train=dataset.X_train,
        )

        pipeline.fit(
            dataset.X_train,
            dataset.y_train,
        )

        pred_valid = pipeline.predict_proba(
            dataset.X_valid
        )[:, 1]

        pred_test = pipeline.predict_proba(
            dataset.X_test
        )[:, 1]

        metrics = evaluate(
            dataset.y_valid,
            pred_valid,
        )

        print(
            f"{model_name} seed={seed} | "
            f"ROC-AUC={metrics['roc_auc']:.6f} | "
            f"PR-AUC={metrics['pr_auc']:.6f}"
        )

        valid_predictions.append(pred_valid)
        test_predictions.append(pred_test)

        results.append({
            "model": model_name,
            "seed": seed,
            **metrics,
        })

        del pipeline

    return (
        np.mean(valid_predictions, axis=0),
        np.mean(test_predictions, axis=0),
        results,
    )


# =========================================================
# MAIN
# =========================================================

def main():
    dataset = get_dataset(
        validation_size=0.2,
        random_seed=DEFAULT_RANDOM_SEED,
    )

    # Train 3 XGB models
    xgb_valid, xgb_test, xgb_results = train_seed_models(
        model_name="XGB",
        model_spec=XGB_SPEC,
        seeds=SEEDS,
        dataset=dataset,
    )

    # Train 3 LGBM models
    lgbm_valid, lgbm_test, lgbm_results = train_seed_models(
        model_name="LGBM",
        model_spec=LGBM_SPEC,
        seeds=SEEDS,
        dataset=dataset,
    )

    # Train 3 HGB models
    hgb_valid, hgb_test, hgb_results = train_seed_models(
        model_name="HGB",
        model_spec=HGB_SPEC,
        seeds=SEEDS,
        dataset=dataset,
    )

    # Train 3 CATB models
    catb_valid, catb_test, catb_results = train_seed_models(
        model_name="CATB",
        model_spec=CATB_SPEC,
        seeds=SEEDS,
        dataset=dataset,
    )

    # Evaluate seed averages individually
    xgb_metrics = evaluate(dataset.y_valid, xgb_valid)
    lgbm_metrics = evaluate(dataset.y_valid, lgbm_valid)
    hgb_metrics = evaluate(dataset.y_valid, hgb_valid)
    catb_metrics = evaluate(dataset.y_valid, catb_valid)

    # Final blend
    blend_valid = (
        XGB_WEIGHT * xgb_valid
        + LGBM_WEIGHT * lgbm_valid
        + HGB_WEIGHT * hgb_valid
        + CATB_WEIGHT * catb_valid
    )

    blend_test = (
        XGB_WEIGHT * xgb_test
        + LGBM_WEIGHT * lgbm_test
        + HGB_WEIGHT * hgb_test
        + CATB_WEIGHT * catb_test
    )

    blend_metrics = evaluate(
        dataset.y_valid,
        blend_valid,
    )

    # Results
    results = pd.DataFrame(
        xgb_results + lgbm_results + hgb_results + catb_results
    )

    family_results = pd.DataFrame([
        {
            "model": "XGB_seed_average",
            **xgb_metrics,
        },
        {
            "model": "LGBM_seed_average",
            **lgbm_metrics,
        },
        {
            "model": "HGB_seed_average",
            **hgb_metrics,
        },
        {
            "model": "CATB_seed_average",
            **catb_metrics,
        },
        {
            "model": "XGB_LGBM_HGB_CATB_seed_ensemble",
            **blend_metrics,
        },
    ])

    print("\nIndividual seed results")
    print(results.to_string(index=False))

    print("\nSeed averaged / ensemble results")
    print(family_results.to_string(index=False))

    # Save metrics
    results.to_csv(
        OUTPUT_DIR / "individual_seed_metrics.csv",
        index=False,
    )

    family_results.to_csv(
        OUTPUT_DIR / "ensemble_metrics.csv",
        index=False,
    )

    # Save predictions for later analysis
    prediction_df = pd.DataFrame({
        "xgb_seed_average": xgb_valid,
        "lgbm_seed_average": lgbm_valid,
        "hgb_seed_average": hgb_valid,
        "catb_seed_average": catb_valid,
        "blend": blend_valid,
        "target": dataset.y_valid,
    })

    prediction_df.to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False,
    )

    # Save submission
    submission = pd.DataFrame({
        "id": dataset.test_ids,
        "is_fraud": blend_test,
    })

    submission_path = (
        OUTPUT_DIR / "seed_ensemble_xgb_lgbm_hgb_catb.csv"
    )

    submission.to_csv(
        submission_path,
        index=False,
    )

    print(f"\n[SAVED] {submission_path}")


if __name__ == "__main__":
    main()
