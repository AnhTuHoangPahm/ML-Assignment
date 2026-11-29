import importlib

from sklearn.pipeline import Pipeline

from ml_challenge.data.preprocessing import build_preprocessor


SKLEARN_MODULES = [
    "sklearn.ensemble",
    "sklearn.neural_network",
    "sklearn.linear_model",
    "sklearn.tree",
    "sklearn.svm",
    "sklearn.neighbors",
]


def resolve_model_class(model_spec: dict):
    """
    Resolve a model class without a static registry.

    Supported:
    1. model.class_path:
       "xgboost.XGBClassifier"
       "sklearn.ensemble.RandomForestClassifier"
    2. model.name:
       "RandomForestClassifier"
       "LogisticRegression"
    """

    class_path = model_spec.get("class_path")

    # Explicit import path
    if class_path:
        module_name, class_name = class_path.rsplit(".", 1)

        module = importlib.import_module(module_name)
        return getattr(module, class_name)

    # Auto-discovery in common sklearn modules
    model_name = model_spec["name"]

    for module_name in SKLEARN_MODULES:
        module = importlib.import_module(module_name)

        model_class = getattr(module, model_name, None)

        if model_class is not None:
            return model_class

    raise ValueError(
        f"Cannot resolve model '{model_name}'. "
        "Use 'class_path' to specify its full import path."
    )


def create_model(model_spec: dict):
    model_class = resolve_model_class(model_spec)
    params = model_spec.get("params", {})
    return model_class(**params)


def build_pipeline(model_spec: dict, X_train):
    preprocessor = build_preprocessor(X_train)
    model = create_model(model_spec)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])