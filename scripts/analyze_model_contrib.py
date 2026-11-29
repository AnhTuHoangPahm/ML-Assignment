import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

# full data on each model's seed avg, and final result
# reuse after running seed avg & ensemble for Leave-one-out then compute ROC-AUC and PR-AUC delta
# to estimate model's contribution to the preiction
PRED_PATH = "outputs/submissions/seed_ensemble/validation_predictions.csv"

WEIGHTS = {
    "xgb_seed_average": 0.40,
    "lgbm_seed_average": 0.40,
    "hgb_seed_average": 0.10,
    "catb_seed_average": 0.10,
}


def evaluate(pred, y):
    return {
        "roc_auc": roc_auc_score(y, pred),
        "pr_auc": average_precision_score(y, pred),
    }


df = pd.read_csv(PRED_PATH)
y = df["target"]

# Full ensemble
full_weights = WEIGHTS.copy()

full_pred = sum(
    df[col] * weight
    for col, weight in full_weights.items()
)

full_metrics = evaluate(full_pred, y)

results = []

results.append({
    "scenario": "full_ensemble",
    "removed_model": None,
    **full_metrics,
    "delta_roc_auc": 0.0,
    "delta_pr_auc": 0.0,
})

# Leave one model out
for removed_model in WEIGHTS:

    remaining = {
        col: weight
        for col, weight in WEIGHTS.items()
        if col != removed_model
    }

    # Normalize weights
    total_weight = sum(remaining.values())

    remaining = {
        col: weight / total_weight
        for col, weight in remaining.items()
    }

    pred = sum(
        df[col] * weight
        for col, weight in remaining.items()
    )

    metrics = evaluate(pred, y)

    results.append({
        "scenario": f"without_{removed_model}",
        "removed_model": removed_model,
        **metrics,
        "delta_roc_auc": metrics["roc_auc"] - full_metrics["roc_auc"],
        "delta_pr_auc": metrics["pr_auc"] - full_metrics["pr_auc"],
    })

result_df = pd.DataFrame(results)

result_df = result_df.sort_values(
    "delta_roc_auc",
    ascending=True,
)

print("\n" + "=" * 80)
print("MODEL CONTRIBUTION: LEAVE-ONE-OUT")
print("=" * 80)

print(result_df.to_string(index=False))

output_path = "outputs/submissions/seed_ensemble/model_contribution.csv"

result_df.to_csv(output_path, index=False)

print(f"\nSaved: {output_path}")