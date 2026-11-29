from pathlib import Path
import sys
import yaml
import json
import time

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

from ml_challenge.config import PROJ_ROOT, CONFIG_DIR, OUTPUT_DIR

# Ensure src/ is importable when running this script directly
SRC_DIR = PROJ_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ml_challenge.data import get_dataset
from ml_challenge.modeling.models import build_pipeline


# --------------------------------------------------
# CONFIG
# --------------------------------------------------

CONFIG_PATH = CONFIG_DIR / "experiments.yaml"
OUTPUT_CV_DIR = OUTPUT_DIR / "cross_validation"
OUTPUT_CV_DIR.mkdir(parents=True, exist_ok=True)

N_SPLITS = 5
SEED = 42

TARGET_MODELS = {
    # "LGBMClassifier",
    # "XGBClassifier",
    # "CatBoostClassifier",
    # "HistGradientBoostingClassifier",
    # "LogisticRegression",
    # "AdaBoostClassifier",
    "MLPClassifier"
}

ENSEMBLES = {
    # "XGB_CATB_50_50": {
    #     "models": ["XGBClassifier", "CatBoostClassifier"],
    #     "weights": [0.5, 0.5],
    # },
    # "XGB_LGBM_50_50": {
    #     "models": ["XGBClassifier", "LGBMClassifier"],
    #     "weights": [0.5, 0.5],
    # },
    # "XGB_LGBM_CAT_1_3": {
    #     "models": ["XGBClassifier", "LGBMClassifier", "CatBoostClassifier"],
    #     "weights": [1/3, 1/3, 1/3],
    # },
    "XGB_LGBM_MLP_1_3": {
        "models": ["XGBClassifier", "LGBMClassifier", "MLPClassifier"],
        "weights": [1/3, 1/3, 1/3],
    },
    "XGB_LGBM_MLP_45_40_15": {
        "models": ["XGBClassifier", "LGBMClassifier", "MLPClassifier"],
        "weights": [0.45, 0.4, 0.15],
    },

}


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_target_experiments(config: dict) -> list[dict]:
    return [
        exp
        for exp in config["experiments"]
        if exp["model"]["name"] in TARGET_MODELS
    ]


def run_cv(model_spec: dict, X: pd.DataFrame, y: pd.Series) -> list[dict]:
    model_name = model_spec["name"]

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    fold_results = []

    for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y), start=1):
        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]

        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        pipeline = build_pipeline(
            model_spec=model_spec,
            X_train=X_train,
        )

        start = time.perf_counter()

        pipeline.fit(X_train, y_train)

        train_time = time.perf_counter() - start

        valid_proba = pipeline.predict_proba(X_valid)[:, 1]

        roc_auc = roc_auc_score(y_valid, valid_proba)
        pr_auc = average_precision_score(y_valid, valid_proba)

        result = {
            "model": model_name,
            "fold": fold,
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
            "train_time_seconds": float(train_time),
        }

        fold_results.append(result)

        print(
            f"[{model_name}] Fold {fold}/{N_SPLITS} | "
            f"ROC-AUC: {roc_auc:.6f} | "
            f"PR-AUC: {pr_auc:.6f} | "
            f"Time: {train_time:.1f}s"
        )

    return fold_results


def summarize_results(fold_results: pd.DataFrame) -> pd.DataFrame:
    summary = (
        fold_results
        .groupby("model")
        .agg(
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            roc_auc_min=("roc_auc", "min"),
            roc_auc_max=("roc_auc", "max"),
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            train_time_mean_seconds=("train_time_seconds", "mean"),
        )
        .reset_index()
    )

    return summary.sort_values(
        "roc_auc_mean",
        ascending=False,
    )


def run_ensemble_cv(
    ensemble_name: str,
    model_specs: list[dict],
    weights: list[float],
    X: pd.DataFrame,
    y: pd.Series,
) -> list[dict]:

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    fold_results = []

    for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y), start=1):

        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]

        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        fold_predictions = []
        total_train_time = 0.0

        # Train each model on the same fold
        for model_spec in model_specs:

            model_name = model_spec["name"]

            pipeline = build_pipeline(
                model_spec=model_spec,
                X_train=X_train,
            )

            start = time.perf_counter()

            pipeline.fit(X_train, y_train)

            train_time = time.perf_counter() - start
            total_train_time += train_time

            valid_proba = pipeline.predict_proba(X_valid)[:, 1]

            fold_predictions.append(valid_proba)

            print(
                f"[{ensemble_name}] Fold {fold}/{N_SPLITS} | "
                f"{model_name} trained | "
                f"Time: {train_time:.1f}s"
            )

        # Weighted blending
        ensemble_proba = np.average(
            np.array(fold_predictions),
            axis=0,
            weights=weights,
        )

        roc_auc = roc_auc_score(y_valid, ensemble_proba)
        pr_auc = average_precision_score(y_valid, ensemble_proba)

        result = {
            "model": ensemble_name,
            "fold": fold,
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
            "train_time_seconds": float(total_train_time),
        }

        fold_results.append(result)

        print(
            f"[{ensemble_name}] Fold {fold}/{N_SPLITS} | "
            f"ROC-AUC: {roc_auc:.6f} | "
            f"PR-AUC: {pr_auc:.6f} | "
            f"Total train time: {total_train_time:.1f}s"
        )

    return fold_results


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    config = load_config(CONFIG_PATH)

    print("[DATA] Loading dataset...")

    # Use the existing pipeline's cached data.
    # CV will use the entire original training dataset instead of
    # the old single train/validation split.
    dataset = get_dataset(
        validation_size=config.get("validation_size", 0.2),
        random_seed=SEED,
    )

    # Reconstruct full training data from the existing cached split.
    X = pd.concat(
        [dataset.X_train, dataset.X_valid],
        ignore_index=True,
    )

    y = pd.concat(
        [dataset.y_train, dataset.y_valid],
        ignore_index=True,
    )

    experiments = get_target_experiments(config)

    print(f"[DATA] Samples: {len(X):,}")
    print(f"[DATA] Features: {X.shape[1]}")
    print(f"[CV] {N_SPLITS}-fold Stratified CV")
    print(f"[CV] Models: {[e['model']['name'] for e in experiments]}")

    all_results = []

    for experiment in experiments:
        model_spec = experiment["model"]

        print("\n" + "=" * 60)
        print(f"[START] {model_spec['name']}")
        print("=" * 60)

        results = run_cv(
            model_spec=model_spec,
            X=X,
            y=y,
        )

        all_results.extend(results)

    # --------------------------------------------------
    # ENSEMBLE CV
    # --------------------------------------------------

    # Get baseline model specifications from experiments.yaml
    model_specs_by_name = {
        exp["model"]["name"]: exp["model"]
        for exp in config["experiments"]
    }

    for ensemble_name, ensemble_config in ENSEMBLES.items():
        model_names = ensemble_config["models"]
        weights = ensemble_config["weights"]

        ensemble_model_specs = [
            model_specs_by_name[name]
            for name in model_names
        ]

        print("\n" + "=" * 60)
        print(f"[START ENSEMBLE] {ensemble_name}")
        print(f"[MODELS] {model_names}")
        print(f"[WEIGHTS] {weights}")
        print("=" * 60)

        results = run_ensemble_cv(
            ensemble_name=ensemble_name,
            model_specs=ensemble_model_specs,
            weights=weights,
            X=X,
            y=y,
        )

        all_results.extend(results)

    fold_df = pd.DataFrame(all_results)
    summary_df = summarize_results(fold_df)

    fold_path = OUTPUT_CV_DIR / "cv_folds.csv"
    summary_path = OUTPUT_CV_DIR / "cv_summary.csv"

    fold_df.to_csv(fold_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 60)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 60)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print(f"\n[SAVED] Fold results: {fold_path}")
    print(f"[SAVED] Summary: {summary_path}")


if __name__ == "__main__":
    main()
