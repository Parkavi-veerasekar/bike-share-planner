import json
import os
import sys
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Allow importing from src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.explainer import DemandExplainer
from src.live_weather import fetch_live_dc_tomorrow

st.set_page_config(
    page_title="Bike-Share Demand Planner",
    page_icon="🚲",
    layout="wide",
)


@st.cache_resource
def load_resources():
    test_df = pd.read_parquet("artifacts/test_predictions.parquet")
    with open("artifacts/model_comparison.json") as f:
        comparison = json.load(f)
    with open("artifacts/tuning_results.json") as f:
        tuning = json.load(f)
    explainer = DemandExplainer()
    return test_df, comparison, tuning, explainer


@st.cache_data(ttl=1800)
def load_live_dc_forecast():
    return fetch_live_dc_tomorrow()


test_df, comparison, tuning, explainer = load_resources()

# --- Sidebar Controls ---
st.sidebar.title("🚲 Planner Controls")

available_dates = sorted(test_df["dteday"].unique())
selected_date = st.sidebar.selectbox(
    "Select Forecast Day (28-Day Test Period)",
    options=available_dates,
    index=6,  # Default to 2012-12-10
)

model_choice = st.sidebar.radio(
    "Select Forecasting Model",
    options=["Tuned LightGBM", "Baseline (Same Hour Last Week)"],
    index=0,
)

# --- Filter Data for Selected Day ---
day_df = test_df[test_df["dteday"] == selected_date].sort_values("hr").copy()
pred_col = "pred_lgbm" if model_choice == "Tuned LightGBM" else "pred_baseline"
model_metrics = next(m for m in comparison if m["model"] == model_choice)

# --- Main Header ---
st.title("🚲 Bike-Share Demand Planner with Explainable Forecasts")
st.caption(
    f"Forecast Date: **{selected_date}** ({pd.to_datetime(selected_date).strftime('%A')}) | "
    f"Active Model: **{model_choice}**"
)

# --- Tabs ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Daily Planner & Explanations",
    "🏆 Model Comparison & Tuning",
    "🧪 Explanation Validation (What-If)",
    "🌍 Live Tomorrow Forecast (D.C.)",
])

# ==============================================================================
# TAB 1: DAILY PLANNER & EXPLANATIONS
# ==============================================================================
with tab1:
    exp = explainer.explain_day(day_df, model_choice=model_choice)
    conf = exp["confidence"]

    # Top KPI Row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted Daily Total", f"{exp['total_pred']:,.0f} bikes")
    c2.metric("Actual Daily Total", f"{day_df['cnt'].sum():,.0f} bikes")
    c3.metric("Test Period MAE", f"{model_metrics['mae']:.2f} bikes/hr")
    c4.metric("Test Period RMSE", f"{model_metrics['rmse']:.2f} bikes/hr")

    # Honest Uncertainty Banner
    if conf["level"] == "High":
        st.success(f"**Forecast Confidence: HIGH** — {conf['summary']}")
    elif conf["level"] == "Medium":
        st.warning(f"**Forecast Confidence: MEDIUM** — {conf['summary']}")
    else:
        st.error(f"**Forecast Confidence: LOW** — {conf['summary']}")

    # 24-Hour Predicted vs. Actual Chart
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=day_df["hr"], y=day_df["cnt"],
        mode="lines+markers", name="Actual Rentals",
        line=dict(color="#1f77b4", width=3),
    ))
    fig.add_trace(go.Scatter(
        x=day_df["hr"], y=day_df[pred_col],
        mode="lines+markers", name=f"Predicted ({model_choice})",
        line=dict(color="#ff7f0e", width=3, dash="dash"),
    ))
    fig.update_layout(
        title=f"Hourly Demand Forecast vs. Actual — {selected_date}",
        xaxis_title="Hour of Day (0–23)",
        yaxis_title="Bike Rentals",
        xaxis=dict(tickmode="linear", dtick=1),
        hovermode="x unified",
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Two-Column Layout: Peak Hours & Recommendation | Natural-Language Explanation
    left_col, right_col = st.columns([1, 1.3])

    with left_col:
        st.subheader("🔥 Top 3 Peak Hours")
        peak_table = pd.DataFrame([
            {"Peak Hour": p["hour"], "Expected Rentals": p["expected_rentals"]}
            for p in exp["peak_explanations"]
        ])
        st.table(peak_table)

        st.subheader("🚚 Operator Rebalancing Plan")
        st.info(exp["recommendation"])

    with right_col:
        st.subheader("💬 Plain-Language Forecast Explanation")
        st.markdown("**Day-Level Overview**")
        st.write(exp["day_explanation"])

        st.markdown("**Why the Top 3 Peak Hours Are Busy**")
        for p in exp["peak_explanations"]:
            st.markdown(f"- **{p['hour']} (~{p['expected_rentals']} bikes):** {p['reason']}")

# ==============================================================================
# TAB 2: MODEL COMPARISON & TUNING
# ==============================================================================
with tab2:
    st.subheader("28-Day Rolling Forecast Comparison (CPU)")
    comp_df = pd.DataFrame(comparison)
    comp_df["selected"] = comp_df["selected"].apply(lambda x: "✅ Selected" if x else "")
    comp_df.columns = ["Model", "Category", "MAE", "RMSE", "Runtime (sec)", "Status"]
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown(
        "**Why Tuned LightGBM Was Selected:** It cuts error nearly in half compared to both "
        "the Same-Hour-Last-Week baseline and classical Holt-Winters, runs the full 28-day "
        "rolling evaluation in under 1 minute on CPU, and supports exact TreeSHAP values for "
        "faithful, plain-language operator explanations."
    )

    st.markdown("---")
    st.subheader("Hyperparameter & Training Window Tuning (Validation Set)")
    tuning_df = pd.DataFrame(tuning)
    tuning_df.columns = [
        "Experiment", "Max Depth", "Learning Rate", "History Window",
        "Val MAE", "Val RMSE", "Runtime (sec)"
    ]
    st.dataframe(tuning_df, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 3: EXPLANATION VALIDATION (WHAT-IF CHECK)
# ==============================================================================
with tab3:
    st.subheader("🧪 Live Explanation Trust Check (Counterfactual Validation)")
    st.write(
        "Verify that the model actually behaves the way the explanation claims. "
        "Adjust the forecasted weather below for the selected day and watch the "
        "LightGBM forecast respond in real time."
    )

    v1, v2 = st.columns(2)
    temp_delta = v1.slider("Change Forecasted Temperature (°C)", -15.0, 15.0, -8.0, step=1.0)
    force_rain = v2.checkbox("Simulate Rain / Snow in Forecast", value=False)

    val_res = explainer.run_explanation_validation(
        day_df, temp_delta_c=temp_delta, force_rain=force_rain
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Original Forecast Total", f"{val_res['original_total']:,.0f} bikes")
    m2.metric("Modified Forecast Total", f"{val_res['modified_total']:,.0f} bikes")
    m3.metric("Net Change", f"{val_res['delta_rentals']:+,.0f} bikes")

    fig_val = go.Figure()
    fig_val.add_trace(go.Scatter(
        x=day_df["hr"], y=val_res["orig_hourly"],
        mode="lines+markers", name="Original Forecast",
        line=dict(color="#1f77b4", width=3),
    ))
    fig_val.add_trace(go.Scatter(
        x=day_df["hr"], y=val_res["mod_hourly"],
        mode="lines+markers", name="Modified Forecast (What-If)",
        line=dict(color="#d62728", width=3, dash="dot"),
    ))
    fig_val.update_layout(
        title=f"Counterfactual Check — {selected_date} (Temp {temp_delta:+.0f}°C, Rain={'Yes' if force_rain else 'No'})",
        xaxis_title="Hour of Day (0–23)",
        yaxis_title="Predicted Rentals",
        xaxis=dict(tickmode="linear", dtick=1),
        hovermode="x unified",
        height=380,
    )
    st.plotly_chart(fig_val, use_container_width=True)

# ==============================================================================
# TAB 4: LIVE TOMORROW FORECAST (WASHINGTON, D.C.)
# ==============================================================================
with tab4:
    header_l, header_r = st.columns([3, 1])
    with header_l:
        st.subheader("🌍 Live Tomorrow Forecast — Washington, D.C.")
        st.caption(
            "Pulls tomorrow's real-time hourly weather forecast from Open-Meteo for Washington, D.C. "
            "(the city behind the UCI dataset) and runs Tuned LightGBM + TreeSHAP live."
        )
    with header_r:
        if st.button("🔄 Refresh Live Weather", use_container_width=True):
            load_live_dc_forecast.clear()

    try:
        live_df = load_live_dc_forecast()
        live_date = live_df["dteday"].iloc[0]
        live_weekday = pd.to_datetime(live_date).strftime("%A")
        live_exp = explainer.explain_day(live_df, model_choice="Tuned LightGBM")
        live_conf = live_exp["confidence"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Forecast Date (D.C.)", f"{live_date}", live_weekday)
        k2.metric("Predicted Total", f"{live_exp['total_pred']:,.0f} bikes")
        k3.metric(
            "Live Temp Range",
            f"{live_df['fcst_temp_c'].min():.1f}°C – {live_df['fcst_temp_c'].max():.1f}°C",
        )
        k4.metric("Peak Hour Demand", f"{live_df['pred_lgbm'].max():,.0f} bikes/hr")

        if live_conf["level"] == "High":
            st.success(f"**Forecast Confidence: HIGH** — {live_conf['summary']}")
        elif live_conf["level"] == "Medium":
            st.warning(f"**Forecast Confidence: MEDIUM** — {live_conf['summary']}")
        else:
            st.error(f"**Forecast Confidence: LOW** — {live_conf['summary']}")

        fig_live = make_subplots(specs=[[{"secondary_y": True}]])
        fig_live.add_trace(
            go.Bar(
                x=live_df["hr"],
                y=live_df["pred_lgbm"],
                name="Predicted Rentals",
                marker_color="#ff7f0e",
                opacity=0.85,
            ),
            secondary_y=False,
        )
        fig_live.add_trace(
            go.Scatter(
                x=live_df["hr"],
                y=live_df["fcst_temp_c"],
                mode="lines+markers",
                name="Forecasted Temp (°C)",
                line=dict(color="#1f77b4", width=3),
            ),
            secondary_y=True,
        )
        fig_live.update_layout(
            title=f"Live Tomorrow Hourly Forecast vs. Weather — {live_date} ({live_weekday})",
            xaxis_title="Hour of Day (0–23, D.C. Local Time)",
            xaxis=dict(tickmode="linear", dtick=1),
            hovermode="x unified",
            height=400,
        )
        fig_live.update_yaxes(title_text="Predicted Bike Rentals", secondary_y=False)
        fig_live.update_yaxes(title_text="Temperature (°C)", secondary_y=True)
        st.plotly_chart(fig_live, use_container_width=True)

        l_col, r_col = st.columns([1, 1.3])
        with l_col:
            st.subheader("🔥 Tomorrow's Top 3 Peak Hours")
            live_peaks = pd.DataFrame([
                {"Peak Hour": p["hour"], "Expected Rentals": p["expected_rentals"]}
                for p in live_exp["peak_explanations"]
            ])
            st.table(live_peaks)

            st.subheader("🚚 Tomorrow's Rebalancing Plan")
            st.info(live_exp["recommendation"])

        with r_col:
            st.subheader("💬 Plain-Language Explanation for Tomorrow")
            st.markdown("**Day-Level Overview**")
            st.write(live_exp["day_explanation"])

            st.markdown("**Why Tomorrow's Top 3 Peak Hours Are Busy**")
            for p in live_exp["peak_explanations"]:
                st.markdown(f"- **{p['hour']} (~{p['expected_rentals']} bikes):** {p['reason']}")

        st.caption(
            "Note: Hourly weather is fetched live from Open-Meteo for Washington, D.C. "
            "Because live 2026 station rental feeds are not connected, recent-ridership lag inputs "
            "are anchored to comparable seasonal and day-type averages from the UCI dataset."
        )
    except Exception as e:
        st.error(f"Could not fetch live weather data right now: {e}")