import json
import urllib.request
import joblib
import numpy as np
import pandas as pd


def _wmo_to_weathersit(code):
    """Map Open-Meteo WMO weather codes to UCI weathersit categories (1-4)."""
    code = int(code)
    if code in (0, 1, 2):
        return 1  # Clear or partly cloudy
    if code in (3, 45, 48):
        return 2  # Misty or cloudy
    if code in (95, 96, 99):
        return 4  # Heavy rain / thunderstorm
    return 3      # Light rain, drizzle, or snow


def _get_uci_season(dt):
    """Match UCI Bike Sharing season encoding (1=Spring/Winter-start, 2=Summer, 3=Fall, 4=Winter)."""
    m, d = dt.month, dt.day
    if (m == 12 and d >= 21) or m in (1, 2) or (m == 3 and d <= 20):
        return 1
    if (m == 3 and d >= 21) or m in (4, 5) or (m == 6 and d <= 20):
        return 2
    if (m == 6 and d >= 21) or m in (7, 8) or (m == 9 and d <= 20):
        return 3
    return 4


def fetch_live_dc_tomorrow(
    model_path="artifacts/best_model.joblib",
    data_path="artifacts/processed_data.parquet",
):
    """Fetch live tomorrow hourly weather for Washington, D.C. and predict demand."""
    # Washington, D.C. coordinates (the city where the UCI dataset was collected)
    url = (
        "https://api.open-meteo.com/v1/forecast"
        "?latitude=38.9072&longitude=-77.0369"
        "&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code"
        "&timezone=America%2FNew_York&forecast_days=2"
    )

    with urllib.request.urlopen(url, timeout=10) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    hourly = payload["hourly"]
    # Index 24:48 corresponds strictly to tomorrow (00:00 to 23:00 local D.C. time)
    times = pd.to_datetime(hourly["time"][24:48])
    live_df = pd.DataFrame({
        "timestamp": times,
        "dteday": times.strftime("%Y-%m-%d"),
        "hr": times.hour,
        "mnth": times.month,
        # UCI weekday convention: 0=Sunday, 1=Monday, ..., 6=Saturday
        "weekday": (times.weekday + 1) % 7,
        "fcst_temp_c": hourly["temperature_2m"][24:48],
        "fcst_hum_pct": hourly["relative_humidity_2m"][24:48],
        "fcst_wind_kmh": hourly["wind_speed_10m"][24:48],
        "fcst_weathersit": [_wmo_to_weathersit(c) for c in hourly["weather_code"][24:48]],
    })

    tomorrow_dt = times[0]
    live_df["season"] = _get_uci_season(tomorrow_dt)
    live_df["holiday"] = 1 if (tomorrow_dt.month, tomorrow_dt.day) in {(1, 1), (7, 4), (12, 25)} else 0
    live_df["workingday"] = np.where(
        (live_df["weekday"].isin([0, 6])) | (live_df["holiday"] == 1), 0, 1
    )
    live_df["yr"] = 1  # Anchor to most recent trained ridership level

    # Populate recent-ridership lag anchors using comparable historical averages
    # (same season, workingday type, and hour from the latest historical year)
    hist_df = pd.read_parquet(data_path)
    recent_hist = hist_df[(hist_df["yr"] == 1) & (hist_df["split"] != "test")]
    workday_flag = int(live_df["workingday"].iloc[0])
    season_flag = int(live_df["season"].iloc[0])

    comparable = recent_hist[
        (recent_hist["season"] == season_flag) & (recent_hist["workingday"] == workday_flag)
    ]
    if comparable.empty:
        comparable = recent_hist[recent_hist["workingday"] == workday_flag]

    hourly_profile = comparable.groupby("hr")["cnt"].mean()
    overall_mean = float(comparable["cnt"].mean())

    live_df["lag_24"] = live_df["hr"].map(hourly_profile).fillna(overall_mean)
    live_df["lag_48"] = live_df["lag_24"]
    live_df["lag_168"] = live_df["lag_24"]
    live_df["lag_336"] = live_df["lag_24"]
    live_df["rolling_mean_24"] = overall_mean
    live_df["rolling_mean_168"] = overall_mean

    # Generate live predictions with the selected Tuned LightGBM model
    bundle = joblib.load(model_path)
    model = bundle["model"]
    features = bundle["features"]
    live_df["pred_lgbm"] = np.clip(model.predict(live_df[features]), 0, None)

    return live_df


if __name__ == "__main__":
    df = fetch_live_dc_tomorrow()
    print(f"Live forecast fetched for Washington, D.C. — {df['dteday'].iloc[0]}")
    print(f"Temp range: {df['fcst_temp_c'].min():.1f}°C to {df['fcst_temp_c'].max():.1f}°C")
    print(f"Predicted total rentals tomorrow: {df['pred_lgbm'].sum():,.0f} bikes")