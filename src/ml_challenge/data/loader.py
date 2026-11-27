from pathlib import Path
import pandas as pd

def load_train_data(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Training file not found: {path}")

    return pd.read_csv(path)

def load_test_data(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Test file not found: {path}")

    return pd.read_csv(path)

def load_data(train_path: str | Path, test_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_train = load_train_data(train_path)
    df_test = load_test_data(test_path)

    return df_train, df_test
