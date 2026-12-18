"""Инструмент для лидов: прогноз трудозатрат, срока и размера ИТ-инициативы.

Запуск:  streamlit run app.py
"""
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from parse_concepts import parse_docx  # noqa: E402
from pipeline import SIZE_LABELS, hours_to_size  # noqa: E402
from train_final import predict_frame  # noqa: E402

SIZE_HINT = {"XS": "до 16 ч", "S": "16–40 ч", "M": "40–80 ч", "L": "80–160 ч", "XL": "160–320 ч", "extreme L": "от 320 ч"}


@st.cache_resource
def load_bundle():
    return joblib.load(ROOT / "models/model.joblib")


def build_row(summary, concept_text, concept_stats, lead_team, teams, systems, stream, analyst, customer):
    row = {
        "Key": "NEW", "Summary": summary,
        "Лидирующая команда": lead_team, "Stream инициатор": stream,
        "Команда исполнитель": ", ".join(teams) if teams else None,
        "Information System": ", ".join(systems) if systems else None,
        "Аналитик ини / исполнитель задачи": analyst or None, "Заказчик": customer or None,
        "concept_text": concept_text or np.nan,
    }
    if concept_text:
        stats = {"concept_chars": len(concept_text), "concept_words": len(concept_text.split()),
                 "concept_paragraphs": concept_text.count("\n") + 1, "concept_tables": np.nan,
                 "concept_images": np.nan, "concept_headings": np.nan}
        stats.update(concept_stats or {})
    else:
        stats = {k: np.nan for k in ["concept_chars", "concept_words", "concept_paragraphs", "concept_tables",
                                     "concept_images", "concept_headings"]}
    row.update(stats)
    return pd.DataFrame([row])


st.set_page_config(page_title="Оценка ИТ-инициативы", page_icon="⏱", layout="wide")
st.title("Оценка трудозатрат и срока ИТ-инициативы")
st.caption("Модель обучена на инициативах 2024–2026 гг. Прогноз — ориентир для лида, а не замена дискавери.")

bundle = load_bundle()
ch = bundle["choices"]

left, right = st.columns([3, 2])
with left:
    summary = st.text_input("Название инициативы *", placeholder="Например: Доработка отчёта по остаткам комиссионного товара")
    up = st.file_uploader("Концепция (docx), необязательно", type=["docx"])
    concept_text, concept_stats = "", {}
    if up is not None:
        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as f:
            f.write(up.getvalue())
        try:
            parsed = parse_docx(Path(f.name))
        except Exception:
            st.error("Не удалось прочитать DOCX. Проверьте файл или вставьте текст.")
            st.stop()
        finally:
            Path(f.name).unlink(missing_ok=True)
        concept_text = parsed.pop("concept_text")
        concept_stats = parsed
        st.success(f"Концепция прочитана: {parsed['concept_words']} слов, таблиц {parsed['concept_tables']}")
    else:
        concept_text = st.text_area("…или вставьте текст концепции", height=140)
with right:
    lead_team = st.selectbox("Лидирующая команда *", ch["Лидирующая команда"])
    teams = st.multiselect("Команды-исполнители *", ch["Команда исполнитель"], default=[lead_team] if lead_team in ch["Команда исполнитель"] else [])
    systems = st.multiselect("Доработываемые информационные системы *", ch["Information System"])
    stream = st.selectbox("Стрим-инициатор", ch["Stream инициатор"])
    with st.expander("Дополнительные сведения, если известны на старте"):
        analyst = st.selectbox("Аналитик", [""] + ch["Аналитик ини / исполнитель задачи"])
        customer = st.selectbox("Заказчик", [""] + ch["Заказчик"])

if st.button("Рассчитать", type="primary", disabled=not (summary.strip() and teams and systems)):
    df = build_row(summary, concept_text, concept_stats, lead_team, teams, systems, stream, analyst, customer)
    res = predict_frame(bundle, df).iloc[0]
    h, d = res["Трудозатраты, ч (прогноз)"], res["Lead time, дни (прогноз)"]
    size = res["Размер (прогноз)"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Трудозатраты", f"{h:.1f} ч", help="Точечный прогноз суммарно по всем ИТ-командам")
    c1.caption(f"Границы P10-P90: {res['Трудозатраты, ч (P10)']:.0f}–{res['Трудозатраты, ч (P90)']:.0f} ч")
    c2.metric("Lead time", f"{d:.1f} дн.")
    c2.caption(f"Границы P10-P90: {res['Lead time, дни (P10)']:.0f}–{res['Lead time, дни (P90)']:.0f} дн.")
    c3.metric("Размер", size, help=SIZE_HINT[size])
    sizes_in_interval = sorted(set(hours_to_size([res['Трудозатраты, ч (P10)'], h, res['Трудозатраты, ч (P90)']])),
                               key=SIZE_LABELS.index)
    c3.caption("Возможный диапазон размеров: " + " – ".join([sizes_in_interval[0], sizes_in_interval[-1]]))
    if size == "extreme L":
        st.warning("Extreme L: плановый срок по регламенту не считается, прогноз Lead time — справочно.")
    if not concept_text:
        st.info("Без текста концепции модель опирается только на название и состав команд/систем — учитывайте неполноту описания.")

    st.subheader("Похожие прошлые инициативы")
    ref = bundle["reference"].set_index("Key")
    keys = [k.strip() for k in res["Похожие прошлые инициативы"].split(",")]
    st.dataframe(ref.loc[[k for k in keys if k in ref.index],
                         ["Summary", "Лидирующая команда", "Размер итоговый", "Трудозатраты (в часах)", "Lead time"]],
                 use_container_width=True)

st.divider()
st.markdown("**Как пользоваться.** Заполните поля со звёздочкой, по возможности приложите концепцию. "
            "На исторической проверке покрытие исходных границ составило около 69% по часам и 71% по дням. Для пакетного прогноза используйте "
            "`python src/predict.py --input file.xlsx`.")
