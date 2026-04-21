"""
Streamlit entry point. Two sections:
  1. Analytics dashboard — sliceable KPIs and charts
  2. Forecasting panel — next-month revenue prediction
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

from src.db import (
    get_date_range,
    get_categories,
    get_regions,
    get_filtered_orders,
    get_monthly_revenue_for_forecast,
)
from src.forecast import predict_next_month

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sales Dashboard",
    page_icon="📈",
    layout="wide",
)

# ── Cached resource loaders ───────────────────────────────────────────────────
# @st.cache_data caches the return value — reruns only when arguments change.
# Without caching, every slider movement re-queries the database.

@st.cache_data
def load_date_range():
    return get_date_range()

@st.cache_data
def load_categories():
    return get_categories()

@st.cache_data
def load_regions():
    return get_regions()

@st.cache_data
def load_filtered_orders(start, end, regions, categories):
    return get_filtered_orders(
        str(start.date()), str(end.date()),
        list(regions), list(categories),
    )

@st.cache_data
def load_monthly_history(category, region):
    return get_monthly_revenue_for_forecast(category, region)


# ── Sidebar filters ───────────────────────────────────────────────────────────
st.sidebar.title("Filters")

min_date, max_date = load_date_range()

date_range = st.sidebar.date_input(
    "Date range",
    value=(min_date.date(), max_date.date()),
    min_value=min_date.date(),
    max_value=max_date.date(),
)

# Guard: user might select only one date during interaction
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date.date(), max_date.date()

all_regions    = load_regions()
all_categories = load_categories()

selected_regions = st.sidebar.multiselect(
    "Regions", all_regions, default=all_regions
)
selected_categories = st.sidebar.multiselect(
    "Categories", all_categories, default=all_categories
)

# Guard: empty selection falls back to all — prevents empty query
if not selected_regions:
    selected_regions = all_regions
if not selected_categories:
    selected_categories = all_categories


# ── Load filtered data ────────────────────────────────────────────────────────
df = load_filtered_orders(
    pd.Timestamp(start_date),
    pd.Timestamp(end_date),
    tuple(selected_regions),
    tuple(selected_categories),
)

# ── Section 1: Dashboard ──────────────────────────────────────────────────────
st.title("📈 Sales Dashboard")
st.caption(f"Data: {start_date} → {end_date}  |  {len(df):,} orders")

if df.empty:
    st.warning("No data found for the selected filters. Adjust the date range, regions, or categories.")
    st.stop()

# KPI calculations
total_revenue  = df["sales"].sum()
total_profit   = df["profit"].sum()
avg_order      = df["sales"].mean()
total_orders   = len(df)

# Month-over-month growth — compare last full month vs previous
df["month"] = df["order_date"].dt.to_period("M")
monthly_totals = df.groupby("month")["sales"].sum().sort_index()

if len(monthly_totals) >= 2:
    mom_growth = (monthly_totals.iloc[-1] - monthly_totals.iloc[-2]) / monthly_totals.iloc[-2] * 100
else:
    mom_growth = 0.0

# KPI cards
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Revenue",    f"${total_revenue:,.0f}")
col2.metric("Total Profit",     f"${total_profit:,.0f}")
col3.metric("Orders",           f"{total_orders:,}")
col4.metric("Avg Order Value",  f"${avg_order:,.2f}")
col5.metric("MoM Growth",       f"{mom_growth:+.1f}%")

st.divider()

# Revenue trend chart
monthly_detail = (
    df.groupby([df["order_date"].dt.to_period("M"), "category"])["sales"]
    .sum()
    .reset_index()
)
monthly_detail["order_date"] = monthly_detail["order_date"].dt.to_timestamp()

fig_trend = px.line(
    monthly_detail,
    x="order_date",
    y="sales",
    color="category",
    title="Monthly revenue by category",
    labels={"order_date": "Month", "sales": "Revenue ($)", "category": "Category"},
    template="plotly_white",
)
fig_trend.update_layout(legend_title_text="Category")
st.plotly_chart(fig_trend, use_container_width=True)

# Two charts side by side
col_left, col_right = st.columns(2)

with col_left:
    region_rev = df.groupby("region")["sales"].sum().reset_index().sort_values("sales", ascending=True)
    fig_region = px.bar(
        region_rev,
        x="sales",
        y="region",
        orientation="h",
        title="Revenue by region",
        labels={"sales": "Revenue ($)", "region": "Region"},
        template="plotly_white",
    )
    st.plotly_chart(fig_region, use_container_width=True)

with col_right:
    top_products = (
        df.groupby("category")["sales"]
        .sum()
        .reset_index()
        .sort_values("sales", ascending=False)
    )
    fig_cat = px.pie(
        top_products,
        values="sales",
        names="category",
        title="Revenue share by category",
        template="plotly_white",
    )
    st.plotly_chart(fig_cat, use_container_width=True)

# Profit vs revenue scatter
st.subheader("Profit vs revenue by region")
fig_scatter = px.scatter(
    df,
    x="sales",
    y="profit",
    color="region",
    size="quantity",
    opacity=0.5,
    title="Order-level profit vs revenue (bubble = quantity)",
    labels={"sales": "Revenue ($)", "profit": "Profit ($)"},
    template="plotly_white",
)
fig_scatter.add_hline(y=0, line_dash="dash", line_color="red", annotation_text="Break-even")
st.plotly_chart(fig_scatter, use_container_width=True)


# ── Section 2: Forecasting ────────────────────────────────────────────────────
st.divider()
st.title("🔮 Revenue Forecast")
st.write("Select a category and region to predict next month's revenue.")

fc_col1, fc_col2 = st.columns(2)
with fc_col1:
    fc_category = st.selectbox("Category", all_categories)
with fc_col2:
    fc_region = st.selectbox("Region", all_regions)

if st.button("Generate forecast", type="primary"):
    monthly_history = load_monthly_history(fc_category, fc_region)

    if len(monthly_history) < 13:
        st.warning("Insufficient history for this combination — need at least 13 months of data.")
    else:
        with st.spinner("Running model..."):
            result = predict_next_month(monthly_history, fc_category, fc_region)

        st.success(f"Forecast for **{result['target_month']}**")

        r1, r2, r3 = st.columns(3)
        r1.metric("Predicted Revenue", f"${result['predicted']:,.0f}")
        r2.metric("Lower bound (−1σ)", f"${result['lower']:,.0f}")
        r3.metric("Upper bound (+1σ)", f"${result['upper']:,.0f}")

        # Historical + forecast chart
        fig_fc = go.Figure()

        fig_fc.add_trace(go.Scatter(
            x=monthly_history["month"],
            y=monthly_history["revenue"],
            name="Historical",
            line=dict(color="#4C72B0", width=2),
        ))

        last_actual_date = monthly_history["month"].max()
        last_actual_val  = monthly_history["revenue"].iloc[-1]
        fc_date          = pd.Timestamp(result["target_month"])

        # Connect the last historical point to the forecast point
        fig_fc.add_trace(go.Scatter(
            x=[last_actual_date, fc_date],
            y=[last_actual_val, result["predicted"]],
            name="Forecast",
            line=dict(color="#C44E52", width=2, dash="dash"),
        ))

        # Confidence band
        fig_fc.add_trace(go.Scatter(
            x=[fc_date, fc_date],
            y=[result["lower"], result["upper"]],
            name="Confidence range",
            mode="markers",
            marker=dict(color="#C44E52", size=10, symbol="line-ew-open"),
        ))

        fig_fc.update_layout(
            title=f"Revenue history + forecast: {fc_category} / {fc_region}",
            xaxis_title="Month",
            yaxis_title="Revenue ($)",
            template="plotly_white",
            legend=dict(orientation="h"),
        )

        st.plotly_chart(fig_fc, use_container_width=True)
        

        st.caption(
            f"Model: {result['model_name']} | "
            f"Test RMSE: {result['model_rmse']} (log scale) | "
            f"R²: {result['model_r2']}"
        )