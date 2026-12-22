"""Converts the 4 raw UCI hospital files into fl_heart/data_raw/<hospital>.json

Before running, put these 4 files in the folder  raw_download  (inside the project folder):
    processed.cleveland.data   processed.hungarian.data
    processed.switzerland.data processed.va.data
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "raw_download"
OUT = ROOT / "fl_heart" / "data_raw"
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

OUT.mkdir(parents=True, exist_ok=True)
for name in ["cleveland", "hungarian", "switzerland", "va"]:
    f = SRC / f"processed.{name}.data"
    if not f.exists():
        raise SystemExit(f"Missing file: {f}\nCopy the 4 processed.*.data files into the raw_download folder first.")
    df = pd.read_csv(f, header=None, names=COLS, na_values="?")
    rows = [[None if pd.isna(v) else float(v) for v in r] for r in df.itertuples(index=False)]
    (OUT / f"{name}.json").write_text(json.dumps(rows, separators=(",", ":")))
    print(f"{name}: {len(df)} records -> fl_heart/data_raw/{name}.json")
print("Done. Next: python scripts\\check_data.py")