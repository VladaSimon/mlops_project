import pandas as pd
import streamlit as st

st.set_page_config(page_title="Airbnb predictions", layout="wide")
st.title("Анализ предсказаний стоимости жилья Airbnb")
st.caption("Сравнение базовой и новой выборок")

baseline_file = st.file_uploader("Базовая выборка", type=["csv"])
new_file = st.file_uploader("Новая выборка", type=["csv"])

if baseline_file is None or new_file is None:
    st.info("Загрузите два CSV с предсказаниями.")
    st.stop()

try:
    baseline = pd.read_csv(baseline_file)
    new = pd.read_csv(new_file)
except (ValueError, UnicodeError, pd.errors.ParserError) as error:
    st.error(f"Не удалось прочитать CSV: {error}")
    st.stop()

if baseline.empty or new.empty:
    st.warning("В одной из таблиц нет строк.")
    st.stop()

reference = baseline["prediction"]
current = new["prediction"]

st.subheader("Количество объектов")
c1, c2 = st.columns(2)
c1.metric("Базовая выборка", len(reference))
c2.metric("Новая выборка", len(current))

st.subheader("Описательная статистика")
stats = pd.DataFrame({
    "Reference": reference.describe(),
    "Current": current.describe(),
})
st.dataframe(stats.round(2))

st.subheader("Распределение предсказаний")
_, bins = pd.cut(pd.concat([reference, current]), bins=10, retbins=True)

hist = pd.DataFrame({
    "Reference": pd.cut(reference, bins, include_lowest=True).value_counts(normalize=True, sort=False),
    "Current": pd.cut(current, bins, include_lowest=True).value_counts(normalize=True, sort=False),
})
hist.index = [f"{i:02d}. {interval.left:.0f}–{interval.right:.0f}" for i, interval in enumerate(hist.index, start=1)]
st.bar_chart(hist, stack=False)

st.subheader("Сравнение среднего и медианы")
comparison = pd.DataFrame({
    "Reference": [reference.mean(), reference.median()],
    "Current": [current.mean(), current.median()],
}, index=["Среднее", "Медиана"])
st.bar_chart(comparison, stack=False)