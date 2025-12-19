import streamlit as st
import pandas as pd
import altair as alt
from sqlalchemy import create_engine

# ==============================
# DATABASE CONFIG (DATA WAREHOUSE)
# ==============================
DB_HOST = "postgres-dwh"
DB_PORT = "5432"
DB_NAME = "pustaka_dwh"
DB_USER = "pustaka_admin"
DB_PASS = "pustaka2025"

CONN_STR = (
    f"postgresql+psycopg2://{DB_USER}:{DB_PASS}"
    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

def get_engine():
    return create_engine(CONN_STR, pool_pre_ping=True)

# ==============================
# LOAD DATA FROM DATA WAREHOUSE
# ==============================
@st.cache_data(show_spinner=True)
def load_fact_sales():
    query = """
        SELECT 
            fs.total_amount,
            fs.profit_margin AS profit,
            fs.quantity,
            dc.category_oltp AS category,
            dl.ship_city     AS city,
            dd.year,
            dd.month,
            dd.quarter
        FROM fact_sales fs
        JOIN dim_category dc
            ON fs.category_id = dc.category_id
        JOIN dim_location dl
            ON fs.location_id = dl.location_id
        JOIN dim_date dd
            ON fs.date_id = dd.date_id
    """

    with get_engine().connect() as conn:
        df = pd.read_sql(query, conn)

    df["category"] = (
        df["category"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    return df

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(
    page_title="📊 Pustaka Intelligence Dashboard",
    layout="wide"
)

st.title("📊 Business Intelligence Dashboard")

df = load_fact_sales()

# ==============================
# FILTER SIDEBAR
# ==============================
st.sidebar.subheader("🔎 Filter Analisis")

years = sorted(df["year"].unique())
selected_years = st.sidebar.multiselect("Tahun", years, default=years)

categories = sorted(df["category"].unique())
selected_categories = st.sidebar.multiselect("Kategori", categories, default=categories)

top_cities = (
    df["city"]
    .value_counts()
    .head(15)
    .index
    .tolist()
)

selected_cities = st.sidebar.multiselect(
    "Kota (Top 15)", top_cities, default=top_cities
)

df_f = df[
    df["year"].isin(selected_years) &
    df["category"].isin(selected_categories) &
    df["city"].isin(selected_cities)
]

if df_f.empty:
    st.warning("⚠ Data kosong setelah filter.")
    st.stop()

# ==============================
# KPI SECTION
# ==============================
c1, c2, c3 = st.columns(3)

c1.metric("💰 Total Profit", f"{df_f['profit'].sum():,.0f}")
c2.metric("📦 Total Transaksi", f"{len(df_f):,}")
c3.metric("📈 Rata-rata Profit", f"{df_f['profit'].mean():,.2f}")

# ==============================
# PROFIT BY CATEGORY
# ==============================
st.subheader("📚 Profit per Kategori")

cat_profit = (
    df_f
    .groupby("category", as_index=False)["profit"]
    .sum()
)

donut = alt.Chart(cat_profit).mark_arc(innerRadius=60).encode(
    theta=alt.Theta("profit:Q", title="Profit"),
    color=alt.Color("category:N", legend=alt.Legend(title="Kategori")),
    tooltip=["category:N", "profit:Q"]
)

st.altair_chart(donut, use_container_width=True)

# ==============================
# PROFIT TREND
# ==============================
st.subheader("📅 Tren Profit Bulanan")

trend = (
    df_f
    .groupby("month", as_index=False)["profit"]
    .sum()
)

area = alt.Chart(trend).mark_area(
    line={"color": "#6366f1"},
    color="#6366f133"
).encode(
    x=alt.X("month:O", title="Bulan"),
    y=alt.Y("profit:Q", title="Profit"),
    tooltip=["month:O", "profit:Q"]
)

st.altair_chart(area, use_container_width=True)
