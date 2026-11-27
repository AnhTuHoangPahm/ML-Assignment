from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X: "pd.DataFrame") -> ColumnTransformer:
    """Build preprocessing transformer based on feature dtypes."""

    import pandas as pd

    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()
    bool_cols = X.select_dtypes(include=["bool"]).columns.tolist()

    transformers = []

    if num_cols:
        num_pipeline = Pipeline([
            ("scaler", StandardScaler())
        ])
        transformers.append(("num", num_pipeline, num_cols))

    if cat_cols:
        cat_pipeline = Pipeline([
            ("encoder", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
        ])
        transformers.append(("cat", cat_pipeline, cat_cols))

    if bool_cols:
        bool_pipeline = Pipeline([
            ("encoder", OneHotEncoder(handle_unknown="ignore", drop="if_binary"))
        ])
        transformers.append(("bool", bool_pipeline, bool_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )
