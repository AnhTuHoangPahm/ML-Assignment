import hashlib
import json
import re
from pathlib import Path

import pandas as pd


def make_experiment_id(model_name, params, dataset_fingerprint, seed):
    payload = {
        "model_name": model_name,
        "params": params,
        "dataset_fingerprint": dataset_fingerprint,
        "seed": seed,
    }

    serialized = json.dumps(
        payload,
        sort_keys=True,
        default=str,
    )

    return hashlib.sha256(serialized.encode()).hexdigest()[:12]

def slugify(value):
    value = str(value).lower()

    value = re.sub(
        r"[^a-z0-9]+",
        "_",
        value,
    )

    return value.strip("_")


def get_experiment_dir(root, model_name, experiment_id):
    model_name_slug = slugify(model_name)
    return Path(root) / model_name_slug / experiment_id


def experiment_completed(experiment_dir):
    required_files = [
        "model.joblib",
        "metrics.json",
        "predictions.csv",
        "metadata.json",
    ]

    return all(
        (experiment_dir / filename).exists()
        for filename in required_files
    )


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def update_leaderboard(root, result):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    leaderboard_path = root / "leaderboard.csv"

    new_row = pd.DataFrame([result])

    if leaderboard_path.exists():
        leaderboard = pd.read_csv(leaderboard_path)

        leaderboard = leaderboard[
            leaderboard["experiment_id"] != result["experiment_id"]
        ]

        leaderboard = pd.concat(
            [leaderboard, new_row],
            ignore_index=True,
        )
    else:
        leaderboard = new_row

    leaderboard = leaderboard.sort_values(
        "roc_auc",
        ascending=False,
    )

    leaderboard.to_csv(leaderboard_path, index=False)

    return leaderboard