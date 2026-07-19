"""
Attrition Dynamics Dashboard
Streamlit app: Executive Overview + 5 analysis pages.

Run with: streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from data_pipeline import build_processed_datasets, EQUIPMENT_COLS
from feature_engineering import build_feature_dataset, ATTRITION_WEIGHTS
from modeling import detect_phases, summarize_phases, moving_average_forecast, arima_forecast, backtest_models

st.set_page_config(page_title="Attrition Dynamics", layout="wide")


@st.cache_data
def load_data():
    cumulative, _ = build_processed_datasets(save=False)
    daily, weekly = build_feature_dataset(save=False)
    return cumulative, daily, weekly


cumulative, daily, weekly = load_data()

EQUIP_DISPLAY = {c: c.replace("_", " ").title() for c in EQUIPMENT_COLS if c in daily.columns}

st.sidebar.title("Attrition Dynamics")
page = st.sidebar.radio(
    "Page",
    ["Executive Overview", "War Timeline Explorer", "Attrition Analysis",
     "War Phase Detection", "Equipment Loss Comparison", "Predictive Modeling", "Methodology"],
)

# ---------------------------------------------------------------------------
if page == "Executive Overview":
    st.title("Executive Overview")

    total_personnel = int(cumulative["personnel"].max())
    total_tanks = int(cumulative["tank"].max())
    avg_daily_personnel = round(daily["personnel_loss"].mean(), 1)
    highest_day = daily.loc[daily["attrition_score"].idxmax(), "date"].strftime("%Y-%m-%d")
    equip_totals = {c: cumulative[c].max() for c in EQUIP_DISPLAY}
    most_lost = max(equip_totals, key=equip_totals.get)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Personnel Losses", f"{total_personnel:,}")
    c2.metric("Total Tanks Lost", f"{total_tanks:,}")
    c3.metric("Avg Daily Personnel Losses", f"{avg_daily_personnel:,}")
    c4.metric("Highest Attrition Day", highest_day)
    c5.metric("Most Lost Category", EQUIP_DISPLAY[most_lost])

    st.plotly_chart(
        px.line(daily, x="date", y="attrition_score_7day_avg", title="7-Day Rolling Attrition Score"),
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
elif page == "War Timeline Explorer":
    st.title("War Timeline Explorer")

    date_range = st.slider(
        "Date range",
        min_value=daily["date"].min().to_pydatetime(),
        max_value=daily["date"].max().to_pydatetime(),
        value=(daily["date"].min().to_pydatetime(), daily["date"].max().to_pydatetime()),
    )
    categories = st.multiselect(
        "Equipment categories",
        options=list(EQUIP_DISPLAY.keys()),
        default=["tank", "aircraft", "helicopter", "APC", "field artillery"],
        format_func=lambda c: EQUIP_DISPLAY[c],
    )

    mask = (daily["date"] >= date_range[0]) & (daily["date"] <= date_range[1])
    view = daily.loc[mask]

    tab1, tab2, tab3 = st.tabs(["Daily Losses", "Cumulative Losses", "7-Day Moving Average"])
    with tab1:
        st.plotly_chart(px.line(view, x="date", y=categories), use_container_width=True)
    with tab2:
        cum_view = cumulative.loc[(cumulative["date"] >= date_range[0]) & (cumulative["date"] <= date_range[1])]
        st.plotly_chart(px.area(cum_view, x="date", y=categories), use_container_width=True)
    with tab3:
        avg_cols = [f"{c}_7day_avg" for c in categories if f"{c}_7day_avg" in view.columns]
        st.plotly_chart(px.line(view, x="date", y=avg_cols), use_container_width=True)

# ---------------------------------------------------------------------------
elif page == "Attrition Analysis":
    st.title("Attrition Analysis")
    st.caption("Are losses increasing or decreasing over time?")

    metric = st.selectbox("Category", options=list(EQUIP_DISPLAY.keys()) + ["personnel_loss"],
                           format_func=lambda c: EQUIP_DISPLAY.get(c, "Personnel"))

    period_labels = {"Early War (first 6mo)": (0, 180),
                      "Mid War (6mo-2yr)": (180, 730),
                      "Recent (last 90 days)": (len(daily) - 90, len(daily))}
    rates = {}
    for label, (start, end) in period_labels.items():
        rates[label] = round(daily[metric].iloc[max(start, 0):end].mean(), 1)

    cols = st.columns(len(rates))
    for col, (label, val) in zip(cols, rates.items()):
        col.metric(label, f"{val}/day")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily["date"], y=daily[metric], name="Daily", opacity=0.3))
    if f"{metric}_7day_avg" in daily.columns:
        fig.add_trace(go.Scatter(x=daily["date"], y=daily[f"{metric}_7day_avg"], name="7-day avg"))
    fig.update_layout(title=f"{EQUIP_DISPLAY.get(metric, 'Personnel')} — Daily Loss Rate")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Unusually High-Loss Days (Z-score > 2)")
    z = (daily[metric] - daily[metric].mean()) / daily[metric].std()
    spikes = daily.loc[z > 2, ["date", metric]].sort_values(metric, ascending=False)
    st.dataframe(spikes.head(15), use_container_width=True)

# ---------------------------------------------------------------------------
elif page == "War Phase Detection":
    st.title("War Phase Detection")
    st.caption("Unsupervised clustering (PCA + KMeans/GMM) over weekly loss-rate features")

    method = st.radio("Clustering method", ["kmeans", "gmm"], horizontal=True)
    n_clusters = st.slider("Number of phases", 2, 6, 3)

    clustered, pca = detect_phases(weekly, n_clusters=n_clusters, method=method)

    fig = px.scatter(clustered, x="week", y="weekly_attrition_score", color=clustered["phase"].astype(str),
                      title="Detected Phases Over Time", labels={"color": "Phase"})
    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.scatter(clustered, x="pca1", y="pca2", color=clustered["phase"].astype(str),
                       hover_data=["week"], title="Phases in PCA Space")
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Phase Summary")
    st.dataframe(summarize_phases(clustered), use_container_width=True)

# ---------------------------------------------------------------------------
elif page == "Equipment Loss Comparison":
    st.title("Equipment Loss Comparison")
    st.caption("Which equipment categories experienced the highest attrition, and how has the mix shifted?")

    weekly_equip_cols = [c for c in weekly.columns if c.startswith("weekly_") and c != "weekly_attrition_score"]
    fig = px.area(weekly, x="week", y=weekly_equip_cols, title="Weekly Loss Composition by Category")
    st.plotly_chart(fig, use_container_width=True)

    totals = {EQUIP_DISPLAY[c]: cumulative[c].max() for c in EQUIP_DISPLAY}
    totals_df = pd.DataFrame(sorted(totals.items(), key=lambda x: -x[1]), columns=["Category", "Total Lost"])
    st.plotly_chart(px.bar(totals_df, x="Category", y="Total Lost", title="Total Losses by Category"),
                     use_container_width=True)

# ---------------------------------------------------------------------------
elif page == "Predictive Modeling":
    st.title("Predictive Modeling")

    metric = st.selectbox("Category to forecast", options=["tank", "aircraft", "personnel_loss", "field artillery"],
                           format_func=lambda c: EQUIP_DISPLAY.get(c, "Personnel"))
    horizon = st.slider("Forecast horizon (days)", 7, 60, 30)

    series = daily[metric].fillna(0)
    ma_fc = moving_average_forecast(series, window=7, horizon=horizon)
    try:
        arima_fc = arima_forecast(series, horizon=horizon)
    except Exception:
        arima_fc = pd.Series([None] * horizon)

    future_dates = pd.date_range(daily["date"].max() + pd.Timedelta(days=1), periods=horizon)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily["date"].tail(120), y=series.tail(120), name="Historical"))
    fig.add_trace(go.Scatter(x=future_dates, y=ma_fc, name="Moving Avg Forecast", line=dict(dash="dot")))
    fig.add_trace(go.Scatter(x=future_dates, y=arima_fc, name="ARIMA Forecast", line=dict(dash="dash")))
    fig.update_layout(title=f"{horizon}-Day Forecast — {EQUIP_DISPLAY.get(metric, 'Personnel')}")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Backtest: Model Comparison (last 30 days)")
    st.dataframe(backtest_models(daily, col=metric, test_size=30), use_container_width=True)

# ---------------------------------------------------------------------------
elif page == "Methodology":
    st.title("Methodology & Limitations")
    st.markdown(f"""
**Data source:** Cumulative daily-reported equipment and personnel losses, with a
separate corrections file applied to prior cumulative totals before differencing.

**Daily loss derivation:** `daily_loss[t] = max(cumulative[t] - cumulative[t-1], 0)`,
applied after merging in retroactive corrections so revisions don't appear as
artificial spikes.

**Attrition Score weighting:**
""")
    st.json(ATTRITION_WEIGHTS)
    st.markdown("""
Weights are a rough proxy for relative strategic/replacement cost, not a
statement about the relative value of losses.

**Limitations:**
- Figures are self-reported by one party to the conflict and are not
  independently verified — treat as a directional, relative indicator of
  attrition intensity rather than an authoritative casualty count.
- Some equipment categories were introduced partway through the reporting
  period, producing structural zeros/NaNs in early data.
- Clustering and forecasting results are descriptive of the reported data,
  not causal claims about battlefield dynamics.
""")
