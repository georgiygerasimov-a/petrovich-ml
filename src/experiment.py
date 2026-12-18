"""Сравнение бейзлайнов и моделей на временной кросс-валидации -> reports/cv_results.csv"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import (TARGETS, CALIB, hours_to_size, FeatureBuilder, KnnSimilar, MedianBaseline, RidgeText, TargetModel,  # noqa: E402
                      load_data, metrics, time_folds, train_mask, make_catboost, CAT_COLS)

ROOT = Path(__file__).resolve().parents[1]


def run(n_splits=5):
    hist, _ = load_data(ROOT / "data/Хакатон_инициативы.xls", ROOT / "data/concepts.csv")
    rows, oof = [], []
    for tname, tcol in TARGETS.items():
        d = hist[train_mask(hist, tcol)].reset_index(drop=True)
        for fold, (tr, te) in enumerate(time_folds(d, n_splits)):
            t0 = time.time()
            dtr, dte = d.iloc[tr], d.iloc[te]
            ytr, yte = dtr[tcol].to_numpy(float), dte[tcol].to_numpy(float)
            preds = {}
            preds["B0 медиана"] = MedianBaseline().fit(dtr, ytr).predict(dte)
            preds["B1 медиана по лид. команде"] = MedianBaseline("Лидирующая команда").fit(dtr, ytr).predict(dte)
            fb = FeatureBuilder().fit(dtr)
            Xtr, Xte = fb.tfidf_matrix(dtr), fb.tfidf_matrix(dte)
            preds["kNN похожие (TF-IDF)"] = KnnSimilar().fit(Xtr, ytr).predict(Xte)
            Ttr, Tte = fb.tabular(dtr), fb.tabular(dte)
            preds["Ridge TF-IDF"] = RidgeText().fit(Xtr, Ttr, ytr).predict(Xte, Tte)
            tm = TargetModel(calib=1.0).fit(fb, dtr, ytr)
            p, parts = tm.predict(fb, dte, parts=True)
            preds["CatBoost"] = parts["catboost"]
            preds["Ансамбль CatBoost+Ridge"] = p
            preds["Ансамбль + поправка на дрейф"] = p * CALIB[tname]
            lo, hi = tm.predict_interval(fb, dte)
            lo, hi = lo * CALIB[tname], hi * CALIB[tname]
            cover = float(np.mean((yte >= lo) & (yte <= hi)))
            # оценка лида (заявленный размер -> середина интервала часов) — только справочно, у контроля её нет
            for name, pr in preds.items():
                m = metrics(yte, pr, with_size=(tname == "hours"))
                rows.append({"target": tname, "fold": fold, "model": name, "n_test": len(te), **m,
                             "interval_cover_80": cover if name.startswith("Ансамбль +") else np.nan})
            o = dte[["Key", "key_num", tcol, "Размер итоговый", "Размер (заявленный на старте)", "Лидирующая команда"]].copy()
            o["target"] = tname
            o["fold"] = fold
            for name, pr in preds.items():
                o[name] = pr
            o["lo"], o["hi"] = lo, hi
            oof.append(o.rename(columns={tcol: "y"}))
            print(f"{tname} шаг {fold}: MAE медиана {metrics(yte, preds['B0 медиана'])['MAE']:.1f} -> модель "
                  f"{metrics(yte, preds['Ансамбль + поправка на дрейф'])['MAE']:.1f} ({time.time()-t0:.0f} с)", flush=True)
    res = pd.DataFrame(rows)
    (ROOT / "reports").mkdir(exist_ok=True)
    res.to_csv(ROOT / "reports/cv_results.csv", index=False)
    pd.concat(oof).to_csv(ROOT / "reports/cv_oof_predictions.csv", index=False)
    summary = res.groupby(["target", "model"]).mean(numeric_only=True).drop(columns=["fold"]).round(3)
    return res


if __name__ == "__main__":
    run()
