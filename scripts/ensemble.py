from pathlib import Path
import re
import joblib
import pandas as pd

from sklearn.metrics import roc_auc_score, average_precision_score

from ml_challenge.config import (
    EXPERIMENT_DIR,
    SUBMISSION_DIR,
    DEFAULT_RANDOM_SEED,
)
from ml_challenge.data import get_dataset

# Existing trained experiments to be used
MODEL_IDS = {
    "XGBClassifier": "4444e0b02ee2",
    "LGBMClassifier": "58eddc56c804",
    "HistGradientBoostingClassifier": "eb5f0ecbf21e",
    "CatBoostClassifier": "bca3f88d934a",
    "AdaBoostClassifier": "df72b694562f",
    "MLPClassifier": "75182bbdf582",
}

# Blend weights
WEIGHTS = [
    # {"XGBClassifier": 0.50, "LGBMClassifier": 0.50},
    # {"XGBClassifier": 1/3, "LGBMClassifier": 1/3, "CatBoostClassifier": 1/3},
    # {"XGBClassifier": 1/3, "LGBMClassifier": 1/3, "AdaBoostClassifier": 1/3},
    # {"XGBClassifier": 1/4, "LGBMClassifier": 1/4, "HistGradientBoostingClassifier": 1/4, "CatBoostClassifier": 1/4}, # equal 4-way
    # {"XGBClassifier": 0.4, "LGBMClassifier": 0.4, "HistGradientBoostingClassifier": 0.1, "CatBoostClassifier": 0.1}, # boosting-core - best
    # {"XGBClassifier": 0.45, "LGBMClassifier": 0.45, "HistGradientBoostingClassifier": 0.05, "CatBoostClassifier": 0.05}, # conservative
    # {"XGBClassifier": 0.45, "LGBMClassifier": 0.4, "MLPClassifier": 0.15},
    # {"XGBClassifier": 0.4, "LGBMClassifier": 0.4, "HistGradientBoostingClassifier": 0.1, "MLPClassifier": 0.1},
    # NO HGB (after run analyze_model_contrib)
    {"XGBClassifier": 0.35, "LGBMClassifier": 0.45, "CatBoostClassifier": 0.2},
]


def validate_weights(blend: dict[str, float]):
    if not blend:
        raise ValueError("Blend weights cannot be empty.")
    unknown = set(blend) - set(MODEL_IDS)
    if unknown:
        raise KeyError(f"Missing experiment IDs in MODEL_IDS for: {sorted(unknown)}")
    if any(weight < 0 for weight in blend.values()):
        raise ValueError(f"Weights must be non-negative: {blend}")
    total = sum(blend.values())
    if abs(total - 1.0) > 1e-8:
        raise ValueError(f"Weights must sum to 1.0, got {total:.8f}: {blend}")


def load_model(model_name, experiment_id):
    model_path = (
        EXPERIMENT_DIR
        / model_name.lower()
        / experiment_id
        / "model.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    return joblib.load(model_path)


def blend_predictions(predictions: dict[str, object], weights: dict[str, float]):
    validate_weights(weights)
    missing = set(weights) - set(predictions)
    if missing:
        raise KeyError(f"Predictions missing models: {sorted(missing)}")
    return sum(weights[name] * predictions[name] for name in weights)



def blend_label(weights: dict[str, float]) -> str:
    parts = []
    for name, weight in weights.items():
        short_name = re.sub(r"Classifier$", "", name).lower()
        parts.append(f"{short_name}{weight:.2f}")
    return "_".join(parts)


def main():
    # Reuse the same dataset and validation split as training
    dataset = get_dataset(
        validation_size=0.2,
        random_seed=DEFAULT_RANDOM_SEED,
    )

    used_models = sorted({name for blend in WEIGHTS for name in blend})
    models = {name: load_model(name, MODEL_IDS[name]) for name in used_models}


    valid_predictions = {
        name: model.predict_proba(dataset.X_valid)[:, 1]
        for name, model in models.items()
    }
    test_predictions = {
        name: model.predict_proba(dataset.X_test)[:, 1]
        for name, model in models.items()
    }


    results = []
    for blend in WEIGHTS:
        label = blend_label(blend)
        valid_pred = blend_predictions(valid_predictions, blend)
        metrics = {
            "blend": label,
            "weights": blend,
            "roc_auc": roc_auc_score(dataset.y_valid, valid_pred),
            "pr_auc": average_precision_score(dataset.y_valid, valid_pred),
        }
        results.append(metrics)
        print(
            f"[{label}] ROC-AUC={metrics['roc_auc']:.6f} | "
            f"PR-AUC={metrics['pr_auc']:.6f}"
        )

    results_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    print("\nEnsemble results:")
    print(results_df.to_string(index=False))

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    for blend in WEIGHTS:
        label = blend_label(blend)
        test_pred = blend_predictions(test_predictions, blend)
        submission = pd.DataFrame({"id": dataset.test_ids, "is_fraud": test_pred})
        path = SUBMISSION_DIR / f"ensemble_{label}.csv"
        submission.to_csv(path, index=False)
        print(f"[SAVED] {path}")


if __name__ == "__main__":
    main()
