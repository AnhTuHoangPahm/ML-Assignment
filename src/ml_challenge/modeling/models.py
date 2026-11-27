from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline

from ml_challenge.data.preprocessing import build_preprocessor


MODEL_REGISTRY = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "extra_trees": ExtraTreesClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "xgboost": XGBClassifier
}


def create_model(model_name: str, params: dict):
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            f"Available: {list(MODEL_REGISTRY)}"
        )

    return MODEL_REGISTRY[model_name](**params)


def build_pipeline(model_name: str, params: dict, X_train):
    preprocessor = build_preprocessor(X_train)
    model = create_model(model_name, params)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])