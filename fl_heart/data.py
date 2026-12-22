"""Data loading and preprocessing for the 4 hospitals (UCI Heart Disease)."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# The 4 hospital files live inside the package (as .json), so they travel with the installed app.
DATA_DIR = Path(__file__).resolve().parent / "data_raw"

HOSPITALS = ["cleveland", "hungarian", "switzerland", "va"]
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

# Fixed (mean, std): identical for every hospital and for the API
NUMERIC = {"age": (54, 9), "trestbps": (132, 19), "chol": (200, 110),
           "thalach": (137, 25), "oldpeak": (0.9, 1.1)}
BINARY = ["sex", "fbs", "exang"]
CATS = {"cp": [1, 2, 3, 4], "restecg": [0, 1, 2],
        "slope": [1, 2, 3], "thal": [3, 6, 7]}
INPUT_DIM = len(NUMERIC) + len(BINARY) + sum(len(v) for v in CATS.values())  # 21


def artifact_dir() -> Path:
    """Where models and results are saved.

    Set HEARTFL_HOME to the project folder so results land in <project>/artifacts.
    Without it they go to ~/fl_heart_artifacts.
    """
    base = os.environ.get("HEARTFL_HOME")
    out = Path(base) / "artifacts" if base else Path.home() / "fl_heart_artifacts"
    out.mkdir(parents=True, exist_ok=True)
    return out


def preprocess(df: pd.DataFrame) -> np.ndarray:
    """Raw patient columns -> 21 clean numeric features."""
    df = df.copy()
    for c in df.columns:                               # '?' / text -> NaN
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["trestbps", "chol"]:                     # 0 really means "unknown"
        df.loc[df[c] == 0, c] = np.nan

    parts = []
    for c, (mean, std) in NUMERIC.items():             # fill gaps, standardize
        parts.append(((df[c].fillna(mean) - mean) / std).to_numpy()[:, None])
    for c in BINARY:                                   # missing binary -> 0
        parts.append(df[c].fillna(0).to_numpy()[:, None])
    for c, values in CATS.items():                     # one-hot encoding
        for v in values:
            parts.append((df[c] == v).astype(float).to_numpy()[:, None])
    return np.hstack(parts).astype(np.float32)


def load_raw(idx: int) -> pd.DataFrame:
    name = HOSPITALS[idx]
    # JSON (not CSV) because Flower only bundles .py/.json/.toml... files into the app
    rows = json.loads((DATA_DIR / f"{name}.json").read_text())
    return pd.DataFrame(rows, columns=COLS)


def load_hospital(idx: int):
    """One hospital's private data -> (X_train, X_test, y_train, y_test)."""
    df = load_raw(idx)
    y = (pd.to_numeric(df["num"], errors="coerce") > 0).astype(np.float32).to_numpy()
    X = preprocess(df.drop(columns=["num", "ca"]))     # ca dropped (mostly missing)
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)