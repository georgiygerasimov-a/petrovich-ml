"""Пакетный прогноз для таблицы инициатив (xls/xlsx/csv с теми же колонками, что в выгрузке).

python src/predict.py --input data/new.xlsx --output predictions/new_predictions.xlsx [--concepts data/concepts.csv]
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_final import predict_frame  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default=str(ROOT / "predictions/predictions.xlsx"))
    ap.add_argument("--concepts", default=str(ROOT / "data/concepts.csv"))
    a = ap.parse_args()
    p = Path(a.input)
    df = pd.read_csv(p) if p.suffix == ".csv" else pd.read_excel(p)
    if Path(a.concepts).exists() and "concept_text" not in df:
        df = df.merge(pd.read_csv(a.concepts), on="Key", how="left")
    out = predict_frame(joblib.load(ROOT / "models/model.joblib"), df)
    out.to_excel(a.output, index=False) if a.output.endswith(".xlsx") else out.to_csv(a.output, index=False)
    print("saved", a.output, out.shape)
