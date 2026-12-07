import os
import numpy as np
import pandas as pd


def build_dataset(raw_path="data/hour.csv", output_path="artifacts/processed_data.parquet"):
    df = pd.read_csv(raw_path)

    # Create a proper hourly timestamp and sort chronologically
    df["timestamp"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Convert normalized weather columns to human-readable units
    # Per UCI dataset documentation: temp / 41 C, hum / 100 %, windspeed / 67 km/h
    df["temp_c"] = df["temp"] * 41.0
    df["hum_pct"] = df["hum"] * 100.0
    df["wind_kmh"] = df["windspeed"] * 67.0

    # --- Legitimate Forecast-Time Weather Proxy ---
    # A real operator only has a day-ahead weather forecast, not exact observed weather.
    # We simulate realistic day-ahead forecast noise (fixed seed for reproducibility).
    rng = np.random.default_rng(42)
    df["fcst_temp_c"] = np.clip(df["temp_c"] + rng.normal(0, 1.5, len(df)), -5, 45)
    df["fcst_hum_pct"] = np.clip(df["hum_pct"] + rng.normal(0, 5.0, len(df)), 0, 100)
    df["fcst_wind_kmh"] = np.clip(df["wind_kmh"] + rng.normal(0, 3.0, len(df)), 0, 67)
    df["fcst_weathersit"] = df["weathersit"]

    # --- Legitimate Lag & Rolling Features (>= 24h shift to prevent leakage) ---
    df["lag_24"] = df["cnt"].shift(24)
    df["lag_48"] = df["cnt"].shift(48)
    df["lag_168"] = df["cnt"].shift(168)   # Same hour last week
    df["lag_336"] = df["cnt"].shift(336)   # Same hour 2 weeks ago

    # Rolling averages strictly using data available 24+ hours before the target hour
    df["rolling_mean_24"] = df["cnt"].shift(24).rolling(window=24, min_periods=12).mean()
    df["rolling_mean_168"] = df["cnt"].shift(24).rolling(window=168, min_periods=72).mean()

    # Drop the initial rows that don't have full 2-week lag history
    df = df.dropna(subset=["lag_336", "rolling_mean_168"]).reset_index(drop=True)

    # --- Strict Chronological Split (Last 28 days = Test, Previous 28 days = Validation) ---
    unique_days = sorted(df["dteday"].unique())
    test_days = set(unique_days[-28:])
    val_days = set(unique_days[-56:-28])

    def assign_split(day):
        if day in test_days:
            return "test"
        elif day in val_days:
            return "val"
        return "train"

    df["split"] = df["dteday"].apply(assign_split)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_parquet(output_path, index=False)

    print("Data pipeline complete!")
    print(f"Total rows: {len(df):,}")
    for split_name in ["train", "val", "test"]:
        sub = df[df["split"] == split_name]
        print(
            f"  {split_name.upper():5s}: {sub['dteday'].nunique():3d} days | "
            f"{len(sub):5,} rows | {sub['dteday'].min()} to {sub['dteday'].max()}"
        )


if __name__ == "__main__":
    build_dataset()