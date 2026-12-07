import json
import os
import sys
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Allow importing from src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.explainer import DemandExplainer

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

st.sidebar.markdown("---")
st.sidebar.caption(
    "**Tip for Demo:** Try `2012-12-25` (Christmas Holiday) or `2012-12-26` "
    "(Bad Weather) to see the Low Confidence warning in action."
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
tab1, tab2, tab3 = st.tabs([
    "📊 Daily Planner & Explanations",
    "🏆 Model Comparison & Tuning",
    "🧪 Explanation Validation (What-If)",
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