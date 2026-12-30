"""Retail Sales Analytics Dashboard
SQL (SQLite) + Pandas + Scikit-learn + Streamlit
"""
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).parent
DB_PATH = BASE / "data" / "retail.db"
QUERY_FILE = BASE / "sql" / "queries.sql"

st.set_page_config(page_title="Retail Analytics Dashboard", page_icon="📊", layout="wide")


# ---------- Data loading ----------
def ensure_database():
    if not DB_PATH.exists():
        subprocess.run([sys.executable, str(BASE / "generate_data.py")], check=True)


@st.cache_data(show_spinner="Loading data from SQLite...")
def load_sales() -> pd.DataFrame:
    ensure_database()
    query = """
        SELECT o.order_id, o.order_date, o.payment_method,
               c.customer_id, c.name AS customer, c.city,
               p.product_id, p.product_name, p.category,
               oi.quantity, p.price, p.cost
        FROM orders o
        JOIN customers c   ON c.customer_id = o.customer_id
        JOIN order_items oi ON oi.order_id = o.order_id
        JOIN products p    ON p.product_id = oi.product_id
    """
    with sqlite3.connect(DB_PATH) as con:
        df = pd.read_sql_query(query, con, parse_dates=["order_date"])
    df["revenue"] = df["quantity"] * df["price"]
    df["profit"] = df["quantity"] * (df["price"] - df["cost"])
    return df


@st.cache_data
def load_saved_queries() -> dict:
    text = QUERY_FILE.read_text(encoding="utf-8")
    parts = re.split(r"^-- name:\s*(.+)$", text, flags=re.MULTILINE)
    return {parts[i].strip(): parts[i + 1].strip() for i in range(1, len(parts), 2)}


def run_sql(query: str) -> pd.DataFrame:
    # Read-only connection so the explorer can never modify the database
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as con:
        return pd.read_sql_query(query, con)


def inr(x: float) -> str:
    return f"₹{x:,.0f}"


# ---------- Analytics helpers ----------
def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    m = (
        df.assign(
            month=df["order_date"].dt.to_period("M").dt.to_timestamp()
        )
        .groupby("month")
        .agg(
            revenue=("revenue", "sum"),
            profit=("profit", "sum"),
            orders=("order_id", "nunique")
        )
    )

    all_months = pd.date_range(
        start=m.index.min(),
        end=m.index.max(),
        freq="MS"
    )

    m = m.reindex(all_months, fill_value=0)
    m.index.name = "month"

    return m.reset_index()


def rfm_table(df: pd.DataFrame) -> pd.DataFrame:
    snapshot = df["order_date"].max() + pd.Timedelta(days=1)
    rfm = (df.groupby(["customer_id", "customer"])
             .agg(recency=("order_date", lambda s: (snapshot - s.max()).days),
                  frequency=("order_id", "nunique"),
                  monetary=("revenue", "sum"))
             .reset_index())
    return rfm


def segment_customers(rfm: pd.DataFrame, k: int) -> pd.DataFrame:
    features = np.log1p(rfm[["recency", "frequency", "monetary"]])
    X = StandardScaler().fit_transform(features)
    rfm = rfm.copy()
    rfm["cluster"] = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
    # Name clusters by average spend so labels are meaningful
    order = rfm.groupby("cluster")["monetary"].mean().sort_values(ascending=False).index
    names = ["Champions", "Loyal", "Potential", "At risk", "Hibernating", "Lost"]
    mapping = {c: names[i] if i < len(names) else f"Segment {i + 1}" for i, c in enumerate(order)}
    rfm["segment"] = rfm["cluster"].map(mapping)
    return rfm


def forecast_revenue(monthly: pd.DataFrame, horizon: int):
    y = monthly["revenue"].to_numpy()
    t = np.arange(len(y))
    month_idx = monthly["month"].dt.month.to_numpy()

    def design(t_arr, m_arr):
        return np.column_stack([t_arr, np.eye(12)[m_arr - 1]])

    model = LinearRegression().fit(design(t, month_idx), y)
    fitted = model.predict(design(t, month_idx))
    mape = float(np.mean(np.abs((y - fitted) / y)) * 100)

    future_months = pd.date_range(monthly["month"].max() + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    future_t = np.arange(len(y), len(y) + horizon)
    preds = model.predict(design(future_t, future_months.month.to_numpy()))
    return pd.DataFrame({"month": future_months, "forecast": preds}), mape


# ---------- UI ----------
df_all = load_sales()

st.title("📊 Retail Sales Analytics Dashboard")
st.caption("SQL · Pandas · Scikit-learn · Streamlit — built on a synthetic e-commerce dataset stored in SQLite.")

with st.sidebar:
    st.header("Filters")
    min_d, max_d = df_all["order_date"].min().date(), df_all["order_date"].max().date()
    date_range = st.date_input("Order date range", (min_d, max_d), min_value=min_d, max_value=max_d)
    categories = st.multiselect("Category", sorted(df_all["category"].unique()), default=sorted(df_all["category"].unique()))
    cities = st.multiselect("City", sorted(df_all["city"].unique()), default=sorted(df_all["city"].unique()))

if len(date_range) != 2:
    st.info("Select both a start and an end date.")
    st.stop()

mask = (
    df_all["order_date"].between(pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]))
    & df_all["category"].isin(categories)
    & df_all["city"].isin(cities)
)
df = df_all[mask]
if df.empty:
    st.warning("No data for the selected filters.")
    st.stop()

tab_overview, tab_products, tab_customers, tab_forecast, tab_sql = st.tabs(
    ["Overview", "Products & Regions", "Customer Segments", "Forecast", "SQL Explorer"])

# --- Overview ---
with tab_overview:
    revenue, profit = df["revenue"].sum(), df["profit"].sum()
    orders = df["order_id"].nunique()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Revenue", inr(revenue))
    c2.metric("Profit", inr(profit), f"{profit / revenue:.1%} margin")
    c3.metric("Orders", f"{orders:,}")
    c4.metric("Avg. order value", inr(revenue / orders))

    monthly = monthly_summary(df)
    st.subheader("Monthly revenue and profit")
    st.line_chart(monthly.set_index("month")[["revenue", "profit"]])

    left, right = st.columns(2)
    with left:
        st.subheader("Revenue by category")
        st.bar_chart(df.groupby("category")["revenue"].sum().sort_values(ascending=False))
    with right:
        st.subheader("Orders by payment method")
        st.bar_chart(df.groupby("payment_method")["order_id"].nunique().sort_values(ascending=False))

# --- Products & regions ---
with tab_products:
    left, right = st.columns(2)
    with left:
        st.subheader("Top 10 products by revenue")
        top = (df.groupby(["product_name", "category"])
                 .agg(units=("quantity", "sum"), revenue=("revenue", "sum"), profit=("profit", "sum"))
                 .sort_values("revenue", ascending=False).head(10).reset_index())
        st.dataframe(top.style.format({"revenue": "₹{:,.0f}", "profit": "₹{:,.0f}"}), hide_index=True, width="stretch")
    with right:
        st.subheader("Revenue by city")
        st.bar_chart(df.groupby("city")["revenue"].sum().sort_values(ascending=False))

    st.subheader("City × category revenue heatmap")
    pivot = df.pivot_table(index="city", columns="category", values="revenue", aggfunc="sum", fill_value=0)
    st.dataframe(pivot.style.format("₹{:,.0f}").background_gradient(cmap="Blues", axis=None), width="stretch")

# --- Customer segments ---
with tab_customers:
    st.subheader("RFM segmentation with K-Means")
    st.write("Customers are scored on **Recency** (days since last order), **Frequency** (orders) and "
             "**Monetary** (total spend), then grouped with K-Means clustering.")
    k = st.slider("Number of segments", 2, 6, 4)
    rfm = segment_customers(rfm_table(df), k)

    summary = (rfm.groupby("segment")
                  .agg(customers=("customer_id", "count"), avg_recency_days=("recency", "mean"),
                       avg_orders=("frequency", "mean"), avg_spend=("monetary", "mean"),
                       total_revenue=("monetary", "sum"))
                  .sort_values("avg_spend", ascending=False).round(1).reset_index())
    st.dataframe(summary, hide_index=True, width="stretch")
    st.scatter_chart(rfm, x="frequency", y="monetary", color="segment")
    st.download_button("Download segments as CSV", rfm.drop(columns="cluster").to_csv(index=False),
                       "customer_segments.csv", "text/csv")

# --- Forecast ---
with tab_forecast:
    st.subheader("Revenue forecast (linear trend + seasonality)")
    horizon = st.slider("Months to forecast", 1, 6, 3)
    monthly = monthly_summary(df)
    if len(monthly) < 6:
        st.info("Need at least 6 months of data in the selected range to forecast. Widen the date filter.")
    else:
        fc, mape = forecast_revenue(monthly, horizon)
        chart = pd.concat([monthly.set_index("month")["revenue"].rename("actual"),
                           fc.set_index("month")["forecast"]], axis=1)
        st.line_chart(chart)
        st.metric("In-sample error (MAPE)", f"{mape:.1f}%")
        st.dataframe(fc.assign(month=fc["month"].dt.strftime("%b %Y"),
                               forecast=fc["forecast"].map(inr)), hide_index=True)
        st.caption("A simple Scikit-learn LinearRegression on a time index plus month-of-year dummies. "
                   "Good for showing the workflow; not a production forecasting model.")

# --- SQL explorer ---
with tab_sql:
    st.subheader("SQL Explorer")
    st.write("Run the saved queries from `sql/queries.sql`, or write your own (read-only).")
    saved = load_saved_queries()
    choice = st.selectbox("Saved queries", ["(custom)"] + list(saved))
    default = saved.get(choice, "SELECT * FROM customers LIMIT 10;")
    query = st.text_area("SQL", default, height=220)
    if st.button("Run query", type="primary"):
        try:
            result = run_sql(query)
            st.success(f"{len(result)} rows returned")
            st.dataframe(result, width="stretch", hide_index=True)
        except Exception as e:
            st.error(f"Query failed: {e}")
