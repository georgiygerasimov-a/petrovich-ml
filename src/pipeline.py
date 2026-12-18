"""Пайплайн кейса «Модель оценки сроков и трудозатрат ИТ-инициатив».

Всё в одном модуле, чтобы и ноутбук, и CLI, и Streamlit-приложение
использовали одни и те же функции.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

TARGET_HOURS = "Трудозатраты (в часах)"
TARGET_LEAD = "Lead time"
TARGETS = {"hours": TARGET_HOURS, "lead": TARGET_LEAD}

SIZE_BINS = [-np.inf, 16, 40, 80, 160, 320, np.inf]
SIZE_LABELS = ["XS", "S", "M", "L", "XL", "extreme L"]
SIZE_ORDER = {s: k for k, s in enumerate(SIZE_LABELS)}

# Признаки, которые известны на момент оценки и заполнены у контрольных инициатив
CAT_COLS = ["Лидирующая команда", "Stream инициатор", "Аналитик ини / исполнитель задачи", "Заказчик", "main_team"]
MULTI_COLS = {"Команда исполнитель": "team", "Information System": "is"}

# Поля-результаты (появляются после оценки/реализации) — в модель не идут
LEAKAGE_COLS = [
    "Размер итоговый", "Status", "Дата взятия в работу", "Дата выкладки",
    "Time in UAT", "Time in Progress", "Ссылка на концепцию",
]
# «Размер (заявленный на старте)» известен до реализации, но у контрольных
# инициатив он пуст на 100%, поэтому в модель его не берём (иначе модель
# опиралась бы на признак, которого не будет при реальном прогнозе).


# ---------------------------------------------------------------- данные
def key_num(s: pd.Series) -> pd.Series:
    return s.astype(str).str.extract(r"(\d+)")[0].astype(int)


def load_data(xls_path: str | Path, concepts_csv: str | Path | None = None):
    """Возвращает (historical, control) с уже присоединёнными концепциями."""
    df = pd.read_excel(xls_path, sheet_name="инициативы 2024-2026", engine="xlrd")
    df["key_num"] = key_num(df["Key"])
    for c in [TARGET_HOURS, TARGET_LEAD]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if concepts_csv is not None and Path(concepts_csv).exists():
        con = pd.read_csv(concepts_csv)
        df = df.merge(con, on="Key", how="left", validate="one_to_one")
    is_control = df["выборка для финала"].astype(str).str.strip().str.lower().eq("да")
    return df.loc[~is_control].reset_index(drop=True), df.loc[is_control].reset_index(drop=True)


def hours_to_size(h) -> np.ndarray:
    return np.asarray(pd.cut(np.asarray(h, dtype=float), bins=SIZE_BINS, labels=SIZE_LABELS, right=False).astype(str), dtype=object)


# ---------------------------------------------------------------- текст
_URL = re.compile(r"https?://\S+")
_SERVICE_LINES = re.compile(
    r"^(INITIATIVE-\d+ — .*Источник концепции.*|Инициатива в Jira.*|Страница Confluence.*|Цифры в разделах целей.*)$",
    re.M,
)


def clean_text(t: str) -> str:
    if not isinstance(t, str):
        return ""
    t = _SERVICE_LINES.sub(" ", t)
    t = _URL.sub(" ", t)
    t = re.sub(r"\bX\b", " ", t)  # плейсхолдеры обезличивания
    t = re.sub(r"\[изображение (удалено|недоступно)\]", " ", t)
    return re.sub(r"\s+", " ", t).lower().strip()


def split_multi(s) -> list[str]:
    if not isinstance(s, str):
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


# ---------------------------------------------------------------- признаки
@dataclass
class FeatureBuilder:
    min_count: int = 8
    n_svd: int = 40
    teams_: list = field(default_factory=list)
    systems_: list = field(default_factory=list)
    tfidf_: TfidfVectorizer | None = None
    svd_: TruncatedSVD | None = None

    @staticmethod
    def _text(df: pd.DataFrame) -> pd.Series:
        summ = df["Summary"].fillna("").map(clean_text)
        con = df.get("concept_text", pd.Series("", index=df.index)).fillna("").map(clean_text)
        return (summ + " ") * 3 + con  # название весомее, повторяем

    def fit(self, df: pd.DataFrame):
        teams = pd.Series([x for s in df["Команда исполнитель"] for x in split_multi(s)]).value_counts()
        systems = pd.Series([x for s in df["Information System"] for x in split_multi(s)]).value_counts()
        self.teams_ = teams[teams >= self.min_count].index.tolist()
        self.systems_ = systems[systems >= self.min_count].index.tolist()
        self.tfidf_ = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.8, max_features=30000, sublinear_tf=True)
        X = self.tfidf_.fit_transform(self._text(df))
        self.svd_ = TruncatedSVD(n_components=self.n_svd, random_state=RANDOM_STATE).fit(X)
        return self

    def tfidf_matrix(self, df: pd.DataFrame):
        return self.tfidf_.transform(self._text(df))

    def tabular(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        teams = df["Команда исполнитель"].map(split_multi)
        systems = df["Information System"].map(split_multi)
        out["n_teams"] = teams.str.len()
        out["n_systems"] = systems.str.len()
        for t in self.teams_:
            out[f"team__{t}"] = teams.map(lambda xs, t=t: int(t in xs))
        for s in self.systems_:
            out[f"is__{s}"] = systems.map(lambda xs, s=s: int(s in xs))
        d = df.copy()
        d["main_team"] = teams.map(lambda xs: xs[0] if xs else "нет")
        for c in CAT_COLS:
            out[c] = d[c].fillna("нет").astype(str).str.strip()
        summ = df["Summary"].fillna("")
        out["summary_len"] = summ.str.len()
        out["summary_words"] = summ.str.split().str.len()
        out["summary_has_digits"] = summ.str.contains(r"\d").astype(int)
        out["summary_is_cr"] = summ.str.contains(r"(?i)\bcr\b|доработк|исправлен|изменени").astype(int)
        out["summary_is_new"] = summ.str.contains(r"(?i)разработ|создан|внедрен|нов[аоы]").astype(int)
        for c in ["concept_chars", "concept_words", "concept_paragraphs", "concept_tables", "concept_images", "concept_headings"]:
            out[c] = df[c] if c in df else np.nan
        out["has_concept"] = out["concept_chars"].notna().astype(int)
        out["concept_log_chars"] = np.log1p(out["concept_chars"].fillna(0))
        Z = self.svd_.transform(self.tfidf_matrix(df))
        for k in range(Z.shape[1]):
            out[f"svd_{k}"] = Z[:, k]
        return out


# ---------------------------------------------------------------- модели
def metrics(y_true, y_pred, with_size: bool = False) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    m = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MedAE": median_absolute_error(y_true, y_pred),
        "bias": float(np.mean(y_pred - y_true)),
    }
    if with_size:
        st, sp = hours_to_size(y_true), hours_to_size(y_pred)
        m["size_acc"] = float(np.mean(st == sp))
        m["size_acc_pm1"] = float(np.mean(np.abs(pd.Series(st).map(SIZE_ORDER).values - pd.Series(sp).map(SIZE_ORDER).values) <= 1))
    return m


class MedianBaseline:
    """Медиана по группе (например, по лидирующей команде); fallback — общая медиана."""

    def __init__(self, by: str | None = None, min_group: int = 5):
        self.by, self.min_group = by, min_group

    def fit(self, df, y):
        self.global_ = float(np.median(y))
        self.map_ = {}
        if self.by:
            g = pd.Series(np.asarray(y), index=df.index).groupby(df[self.by].fillna("нет"))
            self.map_ = {k: float(v.median()) for k, v in g if len(v) >= self.min_group}
        return self

    def predict(self, df):
        if not self.by:
            return np.full(len(df), self.global_)
        return df[self.by].fillna("нет").map(self.map_).fillna(self.global_).to_numpy(float)


class KnnSimilar:
    """Медиана таргета у k самых похожих прошлых инициатив (cosine по TF-IDF)."""

    def __init__(self, k: int = 7):
        self.k = k

    def fit(self, X, y):
        self.nn_ = NearestNeighbors(n_neighbors=self.k + 1, metric="cosine").fit(X)
        self.y_ = np.asarray(y, float)
        return self

    def neighbors(self, X, exclude_self: bool = False):
        dist, idx = self.nn_.kneighbors(X)
        if exclude_self:
            if X.shape[0] != len(self.y_):
                raise ValueError("Для исключения себя нужен исходный порядок обучающих строк")
            # При равных расстояниях строка может быть не первой или не попасть в k+1.
            keep = idx != np.arange(len(idx))[:, None]
            keep &= np.cumsum(keep, axis=1) <= self.k
            return dist[keep].reshape(len(idx), self.k), idx[keep].reshape(len(idx), self.k)
        return dist[:, : self.k], idx[:, : self.k]

    def predict(self, X, exclude_self: bool = False):
        _, idx = self.neighbors(X, exclude_self)
        return np.median(self.y_[idx], axis=1)


class RidgeText:
    """Линейная модель: TF-IDF + one-hot категорий + числовые, таргет в log1p."""

    def __init__(self, alpha: float = 3.0):
        self.alpha = alpha

    def _num(self, T):
        return T.drop(columns=CAT_COLS).filter(regex=r"^(n_|team__|is__|summary_|concept_log|has_concept)")

    def fit(self, Xtxt, T, y):
        self.ohe_ = OneHotEncoder(handle_unknown="ignore", min_frequency=3).fit(T[CAT_COLS])
        self.sc_ = StandardScaler().fit(self._num(T))
        X = sparse.hstack([Xtxt, self.ohe_.transform(T[CAT_COLS]), sparse.csr_matrix(self.sc_.transform(self._num(T)))]).tocsr()
        self.m_ = Ridge(alpha=self.alpha).fit(X, np.log1p(y))
        return self

    def predict(self, Xtxt, T):
        X = sparse.hstack([Xtxt, self.ohe_.transform(T[CAT_COLS]), sparse.csr_matrix(self.sc_.transform(self._num(T)))]).tocsr()
        return np.expm1(self.m_.predict(X)).clip(0)


CALIB = {"hours": 0.85, "lead": 0.85}


def make_catboost(loss: str = "RMSE", iterations: int = 700, quantile: float | None = None):
    from catboost import CatBoostRegressor

    if quantile is not None:
        loss = f"Quantile:alpha={quantile}"
    return CatBoostRegressor(
        loss_function=loss, iterations=iterations, learning_rate=0.03, depth=5,
        l2_leaf_reg=5, random_seed=RANDOM_STATE, verbose=False, thread_count=2,
    )


@dataclass
class TargetModel:
    """Улучшенная модель для одного таргета: CatBoost(log1p) + kNN-признак + Ridge, смешивание."""

    w_cat: float = 0.6
    use_quantiles: bool = True
    calib: float = 1.0  # поправка на дрейф (свежие инициативы меньше), подобрана на временной CV
    q_lo: float = 0.1
    q_hi: float = 0.9

    def fit(self, fb: FeatureBuilder, df: pd.DataFrame, y: np.ndarray):
        y = np.asarray(y, float)
        Xtxt = fb.tfidf_matrix(df)
        T = fb.tabular(df)
        self.knn_ = KnnSimilar(k=7).fit(Xtxt, y)
        T = T.assign(knn_median=np.log1p(self.knn_.predict(Xtxt, exclude_self=True)))
        self.cols_ = list(T.columns)
        self.cat_ = make_catboost().fit(T, np.log1p(y), cat_features=CAT_COLS)
        self.ridge_ = RidgeText().fit(Xtxt, T.drop(columns="knn_median"), y)
        if self.use_quantiles:
            self.q_lo_ = make_catboost(quantile=self.q_lo).fit(T, np.log1p(y), cat_features=CAT_COLS)
            self.q_hi_ = make_catboost(quantile=self.q_hi).fit(T, np.log1p(y), cat_features=CAT_COLS)
        return self

    def _T(self, fb, df):
        Xtxt = fb.tfidf_matrix(df)
        T = fb.tabular(df)
        T = T.assign(knn_median=np.log1p(self.knn_.predict(Xtxt)))
        return Xtxt, T[self.cols_]

    def predict(self, fb, df, parts: bool = False):
        Xtxt, T = self._T(fb, df)
        p_cat = np.expm1(self.cat_.predict(T)).clip(0)
        p_ridge = self.ridge_.predict(Xtxt, T.drop(columns="knn_median"))
        pred = np.expm1(self.w_cat * np.log1p(p_cat) + (1 - self.w_cat) * np.log1p(p_ridge)) * self.calib
        if parts:
            return pred, {"catboost": p_cat, "ridge": p_ridge, "knn": np.expm1(T["knn_median"].to_numpy())}
        return pred

    def predict_interval(self, fb, df):
        _, T = self._T(fb, df)
        lo = np.expm1(self.q_lo_.predict(T)).clip(0) * self.calib
        hi = np.expm1(self.q_hi_.predict(T)).clip(0) * self.calib
        return np.minimum(lo, hi), np.maximum(lo, hi)


# ---------------------------------------------------------------- валидация
def time_folds(df: pd.DataFrame, n_splits: int = 5, min_train_frac: float = 0.4):
    """Expanding window по порядку Key (номер инициативы растёт со временем создания)."""
    order = np.argsort(df["key_num"].to_numpy())
    n = len(order)
    start = int(n * min_train_frac)
    edges = np.linspace(start, n, n_splits + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        yield order[:a], order[a:b]


def train_mask(df, target):
    y = df[target]
    return y.notna() & (y > 0)  # нули — ошибки учёта, в обучение и оценку не берём
