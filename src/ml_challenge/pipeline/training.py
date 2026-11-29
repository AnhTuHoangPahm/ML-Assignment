import json
from pathlib import Path

import joblib
import pandas as pd

from ml_challenge.config import (
    EXPERIMENT_DIR,
    SUBMISSION_DIR,
    OUTPUT_DIR,
    DEFAULT_RANDOM_SEED,
)
from ml_challenge.data import get_dataset
from ml_challenge.modeling.models import build_pipeline
from ml_challenge.modeling.evaluator import evaluate_model
from ml_challenge.experiment_tracker import (
    make_experiment_id,
    get_experiment_dir,
    experiment_completed,
    save_json,
    update_leaderboard,
)

def save_submission(test_ids, test_proba, model_name, experiment_id):
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    submission = pd.DataFrame({
        "id": test_ids,
        "is_fraud": test_proba,
    })
    model_name_slug = model_name.lower().replace(" ", "_")

    submission_path = SUBMISSION_DIR / f"{model_name_slug}_{experiment_id}.csv"

    submission.to_csv(
        submission_path,
        index=False,
    )

    print(f"[SUBMISSION] Saved: {submission_path}")

    return submission_path


def run_experiment(config, dataset):
    model_spec = config["model"]
    model_name = model_spec.get("name", model_spec.get("class_path"))
    params = model_spec.get("params", {})
    seed = config.get("seed", DEFAULT_RANDOM_SEED)

    # Dataset fingerprint from Phase 1/4 cache
    dataset_fingerprint = dataset.metadata["fingerprint"]

    experiment_id = make_experiment_id(
        model_name=model_name,
        params=params,
        dataset_fingerprint=dataset_fingerprint,
        seed=seed,
    )

    experiment_dir = get_experiment_dir(
        EXPERIMENT_DIR,
        model_name,
        experiment_id,
    )

    experiment_dir.mkdir(parents=True, exist_ok=True)
    submission_path = (
        SUBMISSION_DIR
        / f"{model_name.lower().replace(' ', '_')}_{experiment_id}.csv"
    )

    # Skip training if artifacts already exist
    if experiment_completed(experiment_dir):
        with open(
            experiment_dir / "metrics.json",
            encoding="utf-8",
        ) as f:
            metrics = json.load(f)
        
        # recreate submission in case the training is skipped (done before) and earlier submission is missing
        if not submission_path.exists():
            pipeline = joblib.load(
                experiment_dir / "model.joblib"
            )

            test_proba = pipeline.predict_proba(dataset.X_test)[:, 1]

            save_submission(
                test_ids=dataset.test_ids,
                test_proba=test_proba,
                model_name=model_name,
                experiment_id=experiment_id,
            )

        # output
        result = {
            "experiment_id": experiment_id,
            "model": model_name,
            **metrics,
            "status": "cached",
        }

        update_leaderboard(OUTPUT_DIR, result)

        print(f"[SKIP] {model_name}: {experiment_id}")

        return result

    print(f"[TRAIN] {model_name}: {experiment_id}")

    pipeline = build_pipeline(
        model_spec=model_spec,
        X_train=dataset.X_train,
    )

    pipeline.fit(
        dataset.X_train,
        dataset.y_train,
    )

    # Validation evaluation
    valid_proba = pipeline.predict_proba(dataset.X_valid)[:, 1]

    metrics = evaluate_model(
        dataset.y_valid,
        valid_proba,
        threshold=config.get("threshold", 0.5),
    )

    # Test predictions
    test_proba = pipeline.predict_proba(dataset.X_test)[:, 1]

    predictions = pd.DataFrame({
        "id": dataset.test_ids,
        "is_fraud": test_proba
    })

    predictions.to_csv(
        experiment_dir / "predictions.csv",
        index=False,
    )

    # Save Kaggle submission
    save_submission(
        test_ids=dataset.test_ids,
        test_proba=test_proba,
        model_name=model_name,
        experiment_id=experiment_id
    )

    # Save trained pipeline
    joblib.dump(
        pipeline,
        experiment_dir / "model.joblib",
    )

    save_json(
        experiment_dir / "metrics.json",
        metrics,
    )

    save_json(
        experiment_dir / "config.json",
        config,
    )

    metadata = {
        "experiment_id": experiment_id,
        "model": model_name,
        "dataset_fingerprint": dataset_fingerprint,
        "seed": seed,
        "status": "completed",
        "n_train": len(dataset.X_train),
        "n_valid": len(dataset.X_valid),
        "n_test": len(dataset.X_test),
        "n_features": len(dataset.feature_names),
    }

    save_json(
        experiment_dir / "metadata.json",
        metadata,
    )

    result = {
        "experiment_id": experiment_id,
        "model": model_name,
        **metrics,
        "status": "trained",
    }

    update_leaderboard(OUTPUT_DIR, result)

    print(f"[DONE] {model_name} | ROC-AUC: {metrics['roc_auc']:.6f}")

    return result


def run_training(config):
    # Data phase: cache is reused by get_dataset
    dataset = get_dataset(
        validation_size=config.get("validation_size", 0.2),
        random_seed=config.get("seed", DEFAULT_RANDOM_SEED),
        force_rebuild=config.get("force_data_rebuild", False),
    )

    results = []

    for experiment_config in config["experiments"]:
        results.append(
            run_experiment(
                config=experiment_config,
                dataset=dataset,
            )
        )

    return pd.DataFrame(results).sort_values(
        "roc_auc",
        ascending=False,
    )
