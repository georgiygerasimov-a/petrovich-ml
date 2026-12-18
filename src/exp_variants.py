"""Быстрые варианты CatBoost на тех же временных фолдах (для выбора финальной конфигурации)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import (TARGETS, CAT_COLS, SIZE_LABELS, FeatureBuilder, KnnSimilar, RidgeText, load_data, metrics,
                      time_folds, train_mask, make_catboost, hours_to_size, SIZE_BINS)
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
hist, _ = load_data(ROOT / "data/Хакатон_инициативы.xls", ROOT / "data/concepts.csv")
rows = []
for tname, tcol in TARGETS.items():
    d = hist[train_mask(hist, tcol)].reset_index(drop=True)
    for fold, (tr, te) in enumerate(time_folds(d, 5)):
        dtr, dte = d.iloc[tr], d.iloc[te]
        ytr, yte = dtr[tcol].to_numpy(float), dte[tcol].to_numpy(float)
        fb = FeatureBuilder().fit(dtr)
        Xtr, Xte = fb.tfidf_matrix(dtr), fb.tfidf_matrix(dte)
        Ttr, Tte = fb.tabular(dtr), fb.tabular(dte)
        knn = KnnSimilar().fit(Xtr, ytr)
        Ttr["knn_median"] = np.log1p(knn.predict(Xtr, exclude_self=True))
        Tte["knn_median"] = np.log1p(knn.predict(Xte))
        P = {}
        P["base log-RMSE"] = np.expm1(make_catboost().fit(Ttr, np.log1p(ytr), cat_features=CAT_COLS).predict(Tte))
        Ttr2, Tte2 = Ttr.assign(key_num=dtr["key_num"].values), Tte.assign(key_num=dte["key_num"].values)
        P["+key_num"] = np.expm1(make_catboost().fit(Ttr2, np.log1p(ytr), cat_features=CAT_COLS).predict(Tte2))
        P["log-MAE"] = np.expm1(make_catboost(loss="MAE").fit(Ttr, np.log1p(ytr), cat_features=CAT_COLS).predict(Tte))
        P["+key_num log-MAE"] = np.expm1(make_catboost(loss="MAE").fit(Ttr2, np.log1p(ytr), cat_features=CAT_COLS).predict(Tte2))
        P["no text svd"] = np.expm1(make_catboost().fit(Ttr.drop(columns=[c for c in Ttr if c.startswith("svd_")]), np.log1p(ytr), cat_features=CAT_COLS)
                                    .predict(Tte.drop(columns=[c for c in Tte if c.startswith("svd_")])))
        w = np.linspace(0.5, 1.5, len(ytr))[np.argsort(np.argsort(dtr["key_num"].values))]  # свежие важнее
        P["recency w"] = np.expm1(make_catboost().fit(Ttr, np.log1p(ytr), cat_features=CAT_COLS, sample_weight=w).predict(Tte))
        rid = RidgeText().fit(Xtr, Ttr.drop(columns="knn_median"), ytr).predict(Xte, Tte.drop(columns="knn_median"))
        P["ens +key_num"] = np.expm1(0.6 * np.log1p(P["+key_num"]) + 0.4 * np.log1p(rid))
        P["ens base"] = np.expm1(0.6 * np.log1p(P["base log-RMSE"]) + 0.4 * np.log1p(rid))
        if tname == "hours":
            cls = CatBoostClassifier(iterations=500, learning_rate=0.05, depth=5, random_seed=42, verbose=False,
                                     thread_count=2, auto_class_weights=None)
            cls.fit(Ttr2, hours_to_size(ytr), cat_features=CAT_COLS)
            size_pred = cls.predict(Tte2).ravel()
        for name, p in P.items():
            m = metrics(yte, p, with_size=(tname == "hours"))
            rows.append({"target": tname, "fold": fold, "model": name, **m})
        if tname == "hours":
            st = hours_to_size(yte)
            rows.append({"target": tname, "fold": fold, "model": "size classifier", "size_acc": float(np.mean(st == size_pred))})
        print(tname, fold, {k: round(metrics(yte, v)["MAE"], 1) for k, v in P.items()}, flush=True)
res = pd.DataFrame(rows)
print(res.groupby(["target", "model"]).mean(numeric_only=True).drop(columns="fold").round(3).to_string())
res.to_csv(ROOT / "reports/cv_variants.csv", index=False)
