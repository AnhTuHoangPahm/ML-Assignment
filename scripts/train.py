import argparse
from pathlib import Path

import yaml

from ml_challenge.pipeline.training import run_training


def main():
    parser = argparse.ArgumentParser(
        description="Experiment-driven ML training pipeline"
    )

    parser.add_argument(
        "--config",
        default="configs/experiments.yaml",
        help="Path to experiment YAML config",
    )

    args = parser.parse_args()

    config_path = Path(args.config)

    with config_path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)

    results = run_training(config)

    print("\nExperiment Results:")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()