"""Standalone demo of the sentiment dashboard, reading a CSV snapshot.

This is the file to deploy on Streamlit Community Cloud. It reads
dashboard/data/sentiment_summary.csv (one row per product, category, date and
sentiment) instead of PostgreSQL, so it needs no database and no secrets.

    streamlit run dashboard/app_demo.py

The numbers are a snapshot of the pipeline run, not a live query. The full app
(dashboard/app.py) reads PostgreSQL and is what the pipeline feeds.
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DATA = Path(__file__).parent / "data" / "sentiment_summary.csv"

POS = "#0FAB7D"
NEG = "#C0392B"
NEU = "#8A939B"

st.set_page_config(page_title="Customer Feedback Sentiment", page_icon="\U0001F4CA", layout="wide")


@st.cache_data
def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["review_count"] = pd.to_numeric(df["review_count"], errors="coerce").fillna(0).astype(int)
    df["avg_confidence"] = pd.to_numeric(df["avg_confidence"], errors="coerce")
    return df.dropna(subset=["date"])


def show(fig) -> None:
    """Plotly chart, with the older Streamlit argument name as a fallback."""
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:  # older Streamlit builds only know the boolean argument
        st.plotly_chart(fig, use_container_width=True)


if not DATA.exists():
    st.error(f"Snapshot not found: {DATA}. Run scripts/export_demo_snapshot.py first.")
    st.stop()

raw = load(DATA)

st.title("Customer Feedback Sentiment")
st.caption(
    "Amazon Reviews 2023, category All Beauty, 10,000-review sample. "
    "Snapshot of the pipeline run on 3 December 2026; the pipeline itself (Airflow, PostgreSQL) is in the repository."
)

# ---------------------------------------------------------------- filters
cats = sorted(raw["category"].dropna().unique())
lo, hi = raw["date"].min().date(), raw["date"].max().date()
c1, c2 = st.columns([1, 2])
with c1:
    chosen = st.multiselect("Category", cats, default=cats)
with c2:
    span = st.date_input("Date range", value=(lo, hi), min_value=lo, max_value=hi)
start, end = (span if isinstance(span, tuple) and len(span) == 2 else (lo, hi))

df = raw[raw["category"].isin(chosen)]
df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]

if df.empty:
    st.warning("No reviews in that selection.")
    st.stop()

total = int(df["review_count"].sum())
by_sent = df.groupby("sentiment")["review_count"].sum()
pct = (by_sent / total * 100).round(1) if total else by_sent * 0
conf = (df["review_count"] * df["avg_confidence"]).sum() / total if total else 0

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Reviews analysed", f"{total:,}")
k2.metric("Products", f"{df['product_id'].nunique():,}")
k3.metric("Positive", f"{pct.get('positive', 0):.1f}%")
k4.metric("Negative", f"{pct.get('negative', 0):.1f}%")
k5.metric("Avg confidence", f"{conf:.2f}")

# ---------------------------------------------------------------- charts
left, right = st.columns([1, 2])
with left:
    st.subheader("Sentiment distribution")
    donut = by_sent.reset_index(name="reviews")
    fig = px.pie(donut, names="sentiment", values="reviews", hole=0.55,
                 color="sentiment",
                 color_discrete_map={"positive": POS, "negative": NEG, "neutral": NEU})
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=300, showlegend=True)
    show(fig)
with right:
    st.subheader("Sentiment over time")
    freq = st.radio("Group by", ["Day", "Week", "Month"], horizontal=True, index=1)
    rule = {"Day": "D", "Week": "W", "Month": "MS"}[freq]
    trend = (df.set_index("date").groupby([pd.Grouper(freq=rule), "sentiment"])["review_count"]
             .sum().reset_index())
    fig = px.bar(trend, x="date", y="review_count", color="sentiment",
                 color_discrete_map={"positive": POS, "negative": NEG, "neutral": NEU},
                 labels={"review_count": "reviews", "date": ""})
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=300, legend_title="")
    show(fig)

st.subheader("Sentiment by category")
by_cat = (df.groupby(["category", "sentiment"])["review_count"].sum().reset_index())
by_cat["share"] = by_cat["review_count"] / by_cat.groupby("category")["review_count"].transform("sum") * 100
fig = px.bar(by_cat, x="category", y="share", color="sentiment", barmode="stack",
             color_discrete_map={"positive": POS, "negative": NEG, "neutral": NEU},
             labels={"share": "% of reviews", "category": ""})
fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=260, legend_title="")
show(fig)

# ---------------------------------------------------------------- worst products
st.subheader("Products with the highest share of negative reviews")
min_reviews = st.slider("Minimum reviews per product", 1, 100, 5, step=1)
tot = df.groupby(["product_id", "category"])["review_count"].sum()
neg = df[df["sentiment"] == "negative"].groupby(["product_id", "category"])["review_count"].sum()
prod = pd.DataFrame({"reviews": tot, "negative": neg}).fillna(0).reset_index()
prod = prod[prod["reviews"] >= min_reviews]
prod["negative_pct"] = (prod["negative"] / prod["reviews"] * 100).round(1)
prod = prod.sort_values(["negative_pct", "reviews"], ascending=[False, False]).head(12)
if prod.empty:
    st.info("No product reaches that review count.")
else:
    fig = px.bar(prod.iloc[::-1], x="negative_pct", y="product_id", orientation="h",
                 hover_data=["category", "reviews"],
                 labels={"negative_pct": "% negative", "product_id": ""})
    fig.update_traces(marker_color=NEG)
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=380)
    show(fig)
    st.caption(
        "Read this with care: in this sample most products carry one or two reviews. "
        "At a minimum of five, each bar rests on five to nine reviews, so a single review moves it by 11 to 20 points."
    )

st.caption(
    "Data: Amazon Reviews 2023 (McAuley Lab), 10,000-review sample of All Beauty. "
    "Model: cardiffnlp/twitter-roberta-base-sentiment-latest. "
    "This page reads an aggregate snapshot; the pipeline that builds it runs in Airflow against PostgreSQL."
)
