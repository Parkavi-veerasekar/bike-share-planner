import joblib
import numpy as np
import pandas as pd
import shap

# Map technical feature names to plain-language operator categories (zero jargon)
FEATURE_GROUPS = {
    "hr": "Time-of-day & commute pattern",
    "weekday": "Day-of-week pattern",
    "workingday": "Workday vs. weekend schedule",
    "holiday": "Holiday schedule",
    "mnth": "Time of year / season",
    "season": "Time of year / season",
    "yr": "Overall year-over-year ridership growth",
    "fcst_temp_c": "Forecasted temperature",
    "fcst_hum_pct": "Forecasted humidity",
    "fcst_wind_kmh": "Forecasted wind speed",
    "fcst_weathersit": "Forecasted weather conditions (clear vs. rain/mist)",
    "lag_24": "Recent ridership trend (yesterday & past 2 weeks)",
    "lag_48": "Recent ridership trend (yesterday & past 2 weeks)",
    "lag_168": "Recent ridership trend (yesterday & past 2 weeks)",
    "lag_336": "Recent ridership trend (yesterday & past 2 weeks)",
    "rolling_mean_24": "Recent ridership trend (yesterday & past 2 weeks)",
    "rolling_mean_168": "Recent ridership trend (yesterday & past 2 weeks)",
}

WEATHER_LABELS = {
    1: "clear or partly cloudy",
    2: "misty or cloudy",
    3: "light rain or snow",
    4: "heavy rain or snow",
}


class DemandExplainer:
    def __init__(self, model_path="artifacts/best_model.joblib", data_path="artifacts/processed_data.parquet"):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.features = bundle["features"]
        self.shap_explainer = shap.TreeExplainer(self.model)

        # Compute typical comparable day baselines from historical training data only
        hist_df = pd.read_parquet(data_path)
        train_hist = hist_df[hist_df["split"] != "test"]
        self.typical_day_totals = (
            train_hist.groupby(["dteday", "weekday"])["cnt"]
            .sum()
            .groupby("weekday")
            .mean()
            .to_dict()
        )

    def assess_confidence(self, day_df):
        """Flag unusual days (holidays, bad weather, extreme temps/wind) honestly."""
        reasons = []
        if day_df["holiday"].max() == 1:
            reasons.append("it is a public holiday, which has fewer historical examples and irregular travel patterns")
        if day_df["fcst_weathersit"].max() >= 3:
            reasons.append("rain or snow is in the forecast, which causes sharp, harder-to-predict drops in cycling")
        if day_df["fcst_temp_c"].min() < 2.0:
            reasons.append(f"freezing temperatures are forecasted (down to {day_df['fcst_temp_c'].min():.1f}°C)")
        elif day_df["fcst_temp_c"].max() > 35.0:
            reasons.append(f"extreme heat is forecasted (up to {day_df['fcst_temp_c'].max():.1f}°C)")
        if day_df["fcst_wind_kmh"].max() > 35.0:
            reasons.append("strong winds are forecasted")

        if len(reasons) >= 2 or day_df["holiday"].max() == 1 or day_df["fcst_weathersit"].max() >= 4:
            level = "Low"
        elif len(reasons) == 1:
            level = "Medium"
        else:
            level = "High"

        if not reasons:
            summary = "Normal weather and regular calendar schedule—similar conditions appeared often in past data."
        else:
            summary = "Forecast is less reliable because " + "; and ".join(reasons) + "."

        return {"level": level, "summary": summary, "reasons": reasons}

    def _group_shap(self, shap_row):
        grouped = {}
        for feat, val in zip(self.features, shap_row):
            label = FEATURE_GROUPS[feat]
            grouped[label] = grouped.get(label, 0.0) + float(val)
        return sorted(grouped.items(), key=lambda x: abs(x[1]), reverse=True)

    def explain_day(self, day_df, model_choice="Tuned LightGBM"):
        """Generate faithful day-level, top-3 peak-hour, and rebalancing explanations."""
        day_df = day_df.sort_values("hr").reset_index(drop=True)
        weekday_idx = int(day_df["weekday"].iloc[0])
        weekday_name = pd.to_datetime(day_df["dteday"].iloc[0]).strftime("%A")
        typical_total = self.typical_day_totals.get(weekday_idx, 4000.0)
        confidence = self.assess_confidence(day_df)

        pred_col = "pred_lgbm" if model_choice == "Tuned LightGBM" else "pred_baseline"
        total_pred = float(day_df[pred_col].sum())
        diff_vs_typical = total_pred - typical_total
        direction = "higher" if diff_vs_typical >= 0 else "lower"

        top3_df = day_df.nlargest(3, pred_col).sort_values("hr")

        if model_choice == "Tuned LightGBM":
            shap_vals = self.shap_explainer.shap_values(day_df[self.features])
            day_shap_sum = shap_vals.sum(axis=0)
            top_day_drivers = self._group_shap(day_shap_sum)[:3]

            driver_phrases = []
            for label, val in top_day_drivers:
                sign = "+" if val >= 0 else ""
                driver_phrases.append(f"**{label}** ({sign}{val:,.0f} rentals)")

            day_explanation = (
                f"Expected total demand is **{total_pred:,.0f} rentals**, which is about "
                f"**{abs(diff_vs_typical):,.0f} rentals {direction}** than a typical {weekday_name} "
                f"({typical_total:,.0f} rentals). The biggest drivers behind this day's forecast are: "
                + ", ".join(driver_phrases) + "."
            )

            peak_explanations = []
            for _, row in top3_df.iterrows():
                hr = int(row["hr"])
                idx = day_df.index[day_df["hr"] == hr][0]
                hr_drivers = self._group_shap(shap_vals[idx])[:2]
                reasons_txt = "; ".join(
                    f"{lbl} ({'+' if v >= 0 else ''}{v:.0f} rentals)" for lbl, v in hr_drivers
                )
                peak_explanations.append({
                    "hour": f"{hr:02d}:00",
                    "expected_rentals": int(round(row[pred_col])),
                    "reason": f"Driven primarily by {reasons_txt}. Forecasted weather: {WEATHER_LABELS.get(int(row['fcst_weathersit']), 'normal')} at {row['fcst_temp_c']:.1f}°C.",
                })
        else:
            # Faithful explanation for the Baseline (Same Hour Last Week)
            day_explanation = (
                f"The baseline predicts **{total_pred:,.0f} rentals** ({abs(diff_vs_typical):,.0f} {direction} "
                f"than a typical {weekday_name}) simply by copying the exact hourly rentals from **7 days ago** "
                f"(last {weekday_name}). It does not adjust for tomorrow's weather forecast or holidays."
            )
            peak_explanations = []
            for _, row in top3_df.iterrows():
                hr = int(row["hr"])
                val = int(round(row[pred_col]))
                peak_explanations.append({
                    "hour": f"{hr:02d}:00",
                    "expected_rentals": val,
                    "reason": f"Predicted {val} rentals solely because last {weekday_name} at {hr:02d}:00 had {val} rentals.",
                })

        # Actionable rebalancing recommendation based on peak hours
        peak_hours_int = sorted(top3_df["hr"].astype(int).tolist())
        first_peak = peak_hours_int[0]
        rebal_hour = max(0, first_peak - 2)
        recommendation = (
            f"Complete primary bike rebalancing by **{rebal_hour:02d}:00–{max(0, first_peak - 1):02d}:00** "
            f"ahead of the first major surge at **{first_peak:02d}:00** "
            f"(peak hours: {', '.join(f'{h:02d}:00' for h in peak_hours_int)})."
        )
        if confidence["level"] == "Low":
            recommendation += " Keep a standby van on call due to low forecast confidence."

        return {
            "total_pred": round(total_pred, 1),
            "typical_total": round(typical_total, 1),
            "confidence": confidence,
            "day_explanation": day_explanation,
            "peak_explanations": peak_explanations,
            "recommendation": recommendation,
        }

    def run_explanation_validation(self, day_df, temp_delta_c=-8.0, force_rain=False):
        """
        Counterfactual validation check: perturb forecast-time weather inputs and
        verify the LightGBM model moves in the direction the explanation claims.
        """
        orig_X = day_df[self.features].copy()
        mod_X = orig_X.copy()
        mod_X["fcst_temp_c"] = np.clip(mod_X["fcst_temp_c"] + temp_delta_c, -5, 45)
        if force_rain:
            mod_X["fcst_weathersit"] = 3

        orig_pred = np.clip(self.model.predict(orig_X), 0, None)
        mod_pred = np.clip(self.model.predict(mod_X), 0, None)

        return {
            "original_total": round(float(orig_pred.sum()), 1),
            "modified_total": round(float(mod_pred.sum()), 1),
            "delta_rentals": round(float(mod_pred.sum() - orig_pred.sum()), 1),
            "orig_hourly": orig_pred,
            "mod_hourly": mod_pred,
        }


if __name__ == "__main__":
    test_df = pd.read_parquet("artifacts/test_predictions.parquet")
    explainer = DemandExplainer()
    sample_day = test_df[test_df["dteday"] == "2012-12-10"]

    res = explainer.explain_day(sample_day, "Tuned LightGBM")
    print("=== Sample Day Explanation (2012-12-10, Tuned LightGBM) ===")
    print("Confidence:", res["confidence"]["level"], "-", res["confidence"]["summary"])
    print("Day:", res["day_explanation"])
    print("Top 3 Peaks:")
    for p in res["peak_explanations"]:
        print(f"  {p['hour']} ({p['expected_rentals']} bikes): {p['reason']}")
    print("Recommendation:", res["recommendation"])

    val = explainer.run_explanation_validation(sample_day, temp_delta_c=-8.0)
    print(f"\n=== Validation Check (-8°C temp drop) ===")
    print(f"Original: {val['original_total']} -> Modified: {val['modified_total']} (Change: {val['delta_rentals']:+.1f} rentals)")