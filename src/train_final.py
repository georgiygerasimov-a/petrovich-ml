"""Обучает финальные модели на всей истории, сохраняет models/model.joblib
и делает прогноз по контрольным инициативам -> predictions/control_predictions.(csv|xlsx).

Запуск из корня репозитория:  python src/train_final.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import (CALIB, TARGETS, FeatureBuilder, TargetModel, hours_to_size, load_data,  # noqa: E402
                      train_mask)

ROOT = Path(__file__).resolve().parents[1]


def train_all(hist: pd.DataFrame) -> dict:
    bundle = {"targets": {}, "reference": None}
    for tname, tcol in TARGETS.items():
        d = hist[train_mask(hist, tcol)].reset_index(drop=True)
        fb = FeatureBuilder().fit(d)
        tm = TargetModel(calib=CALIB[tname]).fit(fb, d, d[tcol].to_numpy(float))
        bundle["targets"][tname] = {"fb": fb, "model": tm, "train_keys": d["Key"].tolist()}
        print("обучено:", tname, "на", len(d), "инициативах")
    # справочник прошлых инициатив для поиска похожих в инструменте
    bundle["reference"] = hist[["Key", "Summary", "Лидирующая команда", "Команда исполнитель", "Information System",
                                "Размер итоговый", TARGETS["hours"], TARGETS["lead"]]].copy()
    # списки значений для выпадающих списков инструмента
    def uniq_multi(col):
        return sorted({x.strip() for s in hist[col].dropna() for x in str(s).split(",") if x.strip()})
    bundle["choices"] = {
        "Лидирующая команда": sorted(hist["Лидирующая команда"].dropna().unique()),
        "Stream инициатор": sorted(hist["Stream инициатор"].dropna().unique()),
        "Команда исполнитель": uniq_multi("Команда исполнитель"),
        "Information System": uniq_multi("Information System"),
        "Аналитик ини / исполнитель задачи": sorted(hist["Аналитик ини / исполнитель задачи"].dropna().unique()),
        "Заказчик": sorted(hist["Заказчик"].dropna().unique()),
    }
    return bundle


def predict_frame(bundle: dict, df: pd.DataFrame, n_similar: int = 3) -> pd.DataFrame:
    out = pd.DataFrame({"Key": df["Key"].values, "Summary": df["Summary"].values})
    for tname, label in [("hours", "Трудозатраты, ч"), ("lead", "Lead time, дни")]:
        fb, tm = bundle["targets"][tname]["fb"], bundle["targets"][tname]["model"]
        p = tm.predict(fb, df)
        lo, hi = tm.predict_interval(fb, df)
        out[f"{label} (прогноз)"] = np.round(p, 1)
        out[f"{label} (P10)"] = np.round(np.minimum(lo, p), 1)
        out[f"{label} (P90)"] = np.round(np.maximum(hi, p), 1)
    out["Размер (прогноз)"] = hours_to_size(out["Трудозатраты, ч (прогноз)"])
    # похожие прошлые инициативы (по модели трудозатрат)
    fb, tm = bundle["targets"]["hours"]["fb"], bundle["targets"]["hours"]["model"]
    keys = np.array(bundle["targets"]["hours"]["train_keys"])
    _, idx = tm.knn_.neighbors(fb.tfidf_matrix(df))
    out["Похожие прошлые инициативы"] = [", ".join(keys[r[:n_similar]]) for r in idx]
    return out


def main():
    hist, control = load_data(ROOT / "data/Хакатон_инициативы.xls", ROOT / "data/concepts.csv")
    bundle = train_all(hist)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(bundle, ROOT / "models/model.joblib", compress=3)
    pred = predict_frame(bundle, control)
    (ROOT / "predictions").mkdir(exist_ok=True)
    pred.to_csv(ROOT / "predictions/control_predictions.csv", index=False, encoding="utf-8-sig")
    pred.to_excel(ROOT / "predictions/control_predictions.xlsx", index=False)
    print("Прогноз по контролю сохранён:", len(pred), "инициатив; размеры:", pred["Размер (прогноз)"].value_counts().to_dict())


if __name__ == "__main__":
    main()
