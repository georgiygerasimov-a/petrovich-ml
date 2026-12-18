"""Интерпретация модели и аналитика для бизнеса -> reports/figures/*.png, reports/*.csv

Запуск после train_final.py и experiment.py:  python src/analysis.py
"""
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from catboost import Pool  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import (CAT_COLS, SIZE_LABELS, TARGETS, hours_to_size, load_data, split_multi,  # noqa: E402
                      train_mask)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports/figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
C_MAIN, C_BASE, C_ACC = "#2F6DB5", "#A7B4C2", "#E07A2E"


def group_name(col: str) -> str:
    if col.startswith("svd_"):
        return "Текст концепции и названия (смысл)"
    if col == "knn_median":
        return "Похожие прошлые инициативы (kNN)"
    if col.startswith("team__"):
        return "Команда-исполнитель: " + col[6:]
    if col.startswith("is__"):
        return "Система: " + col[4:]
    names = {
        "n_teams": "Число команд-исполнителей", "n_systems": "Число доработываемых систем",
        "Лидирующая команда": "Лидирующая команда", "Stream инициатор": "Стрим-инициатор",
        "Аналитик ини / исполнитель задачи": "Аналитик", "Заказчик": "Заказчик", "main_team": "Главная команда-исполнитель",
        "concept_chars": "Объём концепции", "concept_words": "Объём концепции", "concept_log_chars": "Объём концепции",
        "concept_paragraphs": "Объём концепции", "concept_tables": "Таблицы в концепции", "concept_images": "Картинки в концепции",
        "concept_headings": "Структура концепции", "has_concept": "Есть концепция",
    }
    if col.startswith("summary_"):
        return "Формулировка названия"
    return names.get(col, col)


def shap_importance(bundle, hist, tname):
    tcol = TARGETS[tname]
    d = hist[train_mask(hist, tcol)].reset_index(drop=True)
    fb, tm = bundle["targets"][tname]["fb"], bundle["targets"][tname]["model"]
    _, T = tm._T(fb, d)
    sv = tm.cat_.get_feature_importance(Pool(T, cat_features=CAT_COLS), type="ShapValues")[:, :-1]
    imp = pd.DataFrame({"feature": T.columns, "mean_abs_shap": np.abs(sv).mean(0)})
    imp["group"] = imp["feature"].map(group_name)
    grp = imp.groupby("group")["mean_abs_shap"].sum().sort_values(ascending=False)
    # направление для бинарных признаков: средний SHAP при значении 1
    direction = {}
    for k, c in enumerate(T.columns):
        if c.startswith(("team__", "is__")):
            m = T[c].to_numpy() == 1
            if m.sum() >= 8:
                direction[group_name(c)] = float(sv[m, k].mean())
    return grp, direction, imp


def plot_cv(cv: pd.DataFrame):
    order = ["B0 медиана", "B1 медиана по лид. команде", "kNN похожие (TF-IDF)", "Ridge TF-IDF", "CatBoost",
             "Ансамбль + поправка на дрейф"]
    s = cv.groupby(["target", "model"]).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (t, m, title) in zip(axes, [("hours", "MAE", "Трудозатраты: MAE, ч"), ("lead", "MAE", "Lead time: MAE, дни"),
                                        ("hours", "size_acc", "Попадание в размер (XS…Extreme L)")]):
        vals = [s.loc[(t, o), m] for o in order]
        colors = [C_BASE, C_BASE, C_BASE, C_BASE, C_BASE, C_MAIN]
        bars = ax.barh(range(len(order)), vals, color=colors)
        ax.set_yticks(range(len(order)), [o.replace("Ансамбль + поправка на дрейф", "Итоговая модель") for o in order])
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontweight="bold")
        for b, v in zip(bars, vals):
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" {v:.0%}" if m == "size_acc" else f" {v:.1f}", va="center")
        ax.set_xlim(0, max(vals) * 1.2)
    plt.tight_layout()
    plt.savefig(FIG / "01_cv_comparison.png")
    plt.close()


def plot_importance(grp, title, fname, top=12):
    g = grp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(g) + 1))
    ax.barh(g.index, g.values / g.values.sum() * 100, color=C_MAIN)
    ax.set_xlabel("Доля вклада в прогноз, % (сумма |SHAP|, топ-признаки)")
    ax.set_title(title, loc="left", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG / fname)
    plt.close()


def main():
    hist, control = load_data(ROOT / "data/Хакатон_инициативы.xls", ROOT / "data/concepts.csv")
    bundle = joblib.load(ROOT / "models/model.joblib")
    cv = pd.read_csv(ROOT / "reports/cv_results.csv")
    plot_cv(cv)

    out = {}
    for tname, title in [("hours", "Что определяет трудозатраты"), ("lead", "Что определяет Lead time")]:
        grp, direction, imp = shap_importance(bundle, hist, tname)
        grp.to_csv(ROOT / f"reports/importance_{tname}.csv")
        pd.Series(direction).sort_values().to_csv(ROOT / f"reports/direction_{tname}.csv")
        plot_importance(grp, title, f"02_importance_{tname}.png")
        out[tname] = (grp, direction)

    h = hist[train_mask(hist, TARGETS["hours"])].copy()
    h["size_fact"] = hours_to_size(h[TARGETS["hours"]])

    # 1. системы: медиана часов с системой и без
    rows = []
    systems = pd.Series([x for s in h["Information System"] for x in split_multi(s)]).value_counts()
    for s_name in systems[systems >= 15].index:
        has = h["Information System"].map(lambda v: s_name in split_multi(v))
        rows.append({"Система": s_name, "Инициатив": int(has.sum()),
                     "Медиана ч (с системой)": h.loc[has, TARGETS["hours"]].median(),
                     "Медиана ч (без)": h.loc[~has, TARGETS["hours"]].median(),
                     "Медиана Lead time (с системой)": h.loc[has, TARGETS["lead"]].median()})
    sysdf = pd.DataFrame(rows)
    sysdf["Во сколько раз дороже"] = (sysdf["Медиана ч (с системой)"] / sysdf["Медиана ч (без)"]).round(2)
    sysdf = sysdf.sort_values("Во сколько раз дороже", ascending=False)
    sysdf.to_csv(ROOT / "reports/systems_effect.csv", index=False)
    top = sysdf.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["Система"], top["Во сколько раз дороже"], color=[C_ACC if v > 1.2 else C_BASE for v in top["Во сколько раз дороже"]])
    ax.axvline(1, color="#555", lw=1)
    ax.set_title("Системы, с которыми инициатива дороже\n(медиана часов «с системой» / «без», ≥15 инициатив)", loc="left", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG / "03_systems_effect.png")
    plt.close()

    # 2. число команд и систем
    h["n_teams"] = h["Команда исполнитель"].map(lambda v: len(split_multi(v)))
    h["n_systems"] = h["Information System"].map(lambda v: len(split_multi(v)))
    nt = h[h["n_teams"] > 0].assign(k=lambda x: x["n_teams"].clip(upper=4)).groupby("k")[[TARGETS["hours"], TARGETS["lead"]]].median()
    ns = h[h["n_systems"] > 0].assign(k=lambda x: x["n_systems"].clip(upper=6)).groupby("k")[[TARGETS["hours"], TARGETS["lead"]]].median()
    nt.to_csv(ROOT / "reports/n_teams_effect.csv")
    ns.to_csv(ROOT / "reports/n_systems_effect.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].bar([f"{int(i)}{'+' if i == 4 else ''}" for i in nt.index], nt[TARGETS["hours"]], color=C_MAIN)
    axes[0].set_title("Медиана трудозатрат, ч, по числу команд", loc="left", fontweight="bold")
    axes[1].bar([f"{int(i)}{'+' if i == 6 else ''}" for i in ns.index], ns[TARGETS["hours"]], color=C_MAIN)
    axes[1].set_title("…и по числу доработываемых систем", loc="left", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG / "04_teams_systems_count.png")
    plt.close()

    # 3. точность оценки лидов по командам: заявленный размер vs фактический
    hl = h.dropna(subset=["Размер (заявленный на старте)"]).copy()
    order = {s: k for k, s in enumerate(SIZE_LABELS)}
    hl["decl"] = hl["Размер (заявленный на старте)"].map(order)
    hl["fact"] = hl["size_fact"].map(order)
    hl["hit"] = hl["decl"] == hl["fact"]
    hl["under"] = hl["fact"] > hl["decl"]
    team = hl.groupby("Лидирующая команда").agg(n=("hit", "size"), hit=("hit", "mean"), under=("under", "mean"))
    team = team[team.n >= 15].sort_values("hit")
    team.to_csv(ROOT / "reports/lead_accuracy_by_team.csv")
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(team) + 1.2))
    ax.barh(team.index, team["hit"] * 100, color=C_MAIN, label="угадали размер")
    ax.barh(team.index, team["under"] * 100, left=team["hit"] * 100, color=C_ACC, label="недооценили")
    ax.set_xlim(0, 100)
    ax.set_xlabel("% инициатив")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    ax.set_title(f"Как лиды попадают в размер на старте (всего {hl['hit'].mean():.0%} попаданий)", loc="left", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG / "05_lead_accuracy_by_team.png", bbox_inches="tight")
    plt.close()

    # 4. команды на сопоставимых инициативах: факт / медиана своего размера
    med_by_size = h.groupby("Размер итоговый")[TARGETS["hours"]].median()
    h["ratio_to_size"] = h[TARGETS["hours"]] / h["Размер итоговый"].map(med_by_size)
    comp = h.groupby("Лидирующая команда").agg(n=("ratio_to_size", "size"), ratio=("ratio_to_size", "median"),
                                                lead_med=(TARGETS["lead"], "median"), hours_med=(TARGETS["hours"], "median"))
    comp = comp[comp.n >= 15].sort_values("lead_med")
    comp.to_csv(ROOT / "reports/teams_comparable.csv")
    # Lead time при одном размере (M) по командам
    m = h[h["Размер итоговый"].isin(["S", "M"])].groupby("Лидирующая команда")[TARGETS["lead"]].agg(["size", "median"])
    m = m[m["size"] >= 10].sort_values("median")
    m.to_csv(ROOT / "reports/lead_time_size_SM_by_team.csv")
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(m) + 1.2))
    ax.barh(m.index, m["median"], color=C_MAIN)
    for k, (v, n) in enumerate(zip(m["median"], m["size"])):
        ax.text(v, k, f" {v:.0f} дн. (n={n})", va="center", fontsize=9)
    ax.set_xlim(0, m["median"].max() * 1.35)
    ax.set_title("Lead time на сопоставимых инициативах (S и M), медиана", loc="left", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG / "06_lead_time_SM_by_team.png")
    plt.close()

    # 5. факт vs прогноз на последнем временном фолде
    oof = pd.read_csv(ROOT / "reports/cv_oof_predictions.csv")
    last = oof[(oof.target == "hours")]
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.scatter(last["y"], last["Ансамбль + поправка на дрейф"], s=10, alpha=.5, color=C_MAIN)
    lim = [1, 2000]
    ax.plot(lim, lim, color="#555", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Факт, ч"); ax.set_ylabel("Прогноз, ч")
    ax.set_title("Прогноз vs факт (временная CV)", loc="left", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG / "07_pred_vs_fact.png")
    plt.close()

    # 6. оценка лида vs модель на одних и тех же инициативах
    col = "Ансамбль + поправка на дрейф"
    r = last.dropna(subset=["Размер (заявленный на старте)"])
    st = hours_to_size(r["y"])
    mid = {"XS": 8, "S": 28, "M": 60, "L": 120, "XL": 240, "extreme L": 640}
    lead_vs = pd.DataFrame({
        "Оценка": ["Размер, заявленный лидом на старте", "Модель (без оценки лида)", "Бейзлайн-медиана"],
        "Попадание в размер": [np.mean(r["Размер (заявленный на старте)"].values == st), np.mean(hours_to_size(r[col]) == st),
                               np.mean(hours_to_size(r["B0 медиана"]) == st)],
        "MAE, ч": [np.mean(np.abs(r["Размер (заявленный на старте)"].map(mid) - r["y"])), np.mean(np.abs(r[col] - r["y"])),
                   np.mean(np.abs(r["B0 медиана"] - r["y"]))],
        "n": len(r),
    })
    lead_vs.to_csv(ROOT / "reports/lead_vs_model.csv", index=False)

    with open(ROOT / "reports/analysis_summary.txt", "w") as f:
        for t in ["hours", "lead"]:
            f.write(f"== importance {t}\n{out[t][0].head(15).round(4).to_string()}\n")
            f.write(f"== direction {t} (средний SHAP в log-шкале, >0 — дороже)\n{pd.Series(out[t][1]).sort_values().round(3).to_string()}\n")
        f.write(f"== systems\n{sysdf.to_string()}\n== n_teams\n{nt.to_string()}\n== n_systems\n{ns.to_string()}\n")
        f.write(f"== lead accuracy by team\n{team.round(3).to_string()}\noverall hit {hl['hit'].mean():.3f} under {hl['under'].mean():.3f} over {(hl['fact'] < hl['decl']).mean():.3f}\n")
        f.write(f"== teams comparable\n{comp.round(2).to_string()}\n== lead time size M\n{m.to_string()}\n== lead vs model\n{lead_vs.round(3).to_string()}\n")
    print("Графики и таблицы сохранены в reports/ (сводка — reports/analysis_summary.txt)")


if __name__ == "__main__":
    main()
