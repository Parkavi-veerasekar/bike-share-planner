import json
import os
import time
import warnings
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

FEATURES = [
    "hr", "weekday", "workingday", "holiday", "mnth", "season", "yr",
    "fcst_temp_c", "fcst_hum_pct", "fcst_wind_kmh", "fcst_weathersit",
    "lag_24", "lag_48", "lag_168", "lag_336",
    "rolling_mean_24", "rolling_mean_168",
]


def eval_metrics(y_true, y_pred):
    y_pred = np.clip(y_pred, 0, None)
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
    }


def run_tuning(df):
    """Tune 3 settings (max_depth, learning_rate, training window) on the validation set."""
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]

    experiments = [
        {"name": "Default (depth=6, lr=0.05, full history)", "max_depth": 6, "learning_rate": 0.05, "window_days": None},
        {"name": "Shallower Trees (depth=4, lr=0.05, full)", "max_depth": 4, "learning_rate": 0.05, "window_days": None},
        {"name": "Deeper Trees (depth=10, lr=0.05, full)", "max_depth": 10, "learning_rate": 0.05, "window_days": None},
        {"name": "Faster Learning (depth=6, lr=0.10, full)", "max_depth": 6, "learning_rate": 0.10, "window_days": None},
        {"name": "Recent Window (depth=6, lr=0.05, last 180d)", "max_depth": 6, "learning_rate": 0.05, "window_days": 180},
    ]

    results = []
    best_cfg = None
    best_mae = float("inf")

    for cfg in experiments:
        sub_train = train_df
        if cfg["window_days"] is not None:
            cutoff = train_df["timestamp"].max() - pd.Timedelta(days=cfg["window_days"])
            sub_train = train_df[train_df["timestamp"] >= cutoff]

        t0 = time.time()
        model = lgb.LGBMRegressor(
            n_estimators=250,
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            random_state=42,
            verbose=-1,
        )
        model.fit(sub_train[FEATURES], sub_train["cnt"])
        preds = np.clip(model.predict(val_df[FEATURES]), 0, None)
        elapsed = round(time.time() - t0, 2)

        m = eval_metrics(val_df["cnt"], preds)
        results.append({
            "experiment": cfg["name"],
            "max_depth": cfg["max_depth"],
            "learning_rate": cfg["learning_rate"],
            "window_days": cfg["window_days"] or "All",
            "val_mae": m["mae"],
            "val_rmse": m["rmse"],
            "runtime_sec": elapsed,
        })

        if m["mae"] < best_mae:
            best_mae = m["mae"]
            best_cfg = cfg

    return results, best_cfg


def run_rolling_test(df, best_cfg):
    """Run strict rolling 24-hour-ahead forecasts across all 28 test days."""
    test_days = sorted(df[df["split"] == "test"]["dteday"].unique())
    test_df = df[df["split"] == "test"].copy()

    # 1. Baseline: Same Hour Last Week (lag_168)
    t0 = time.time()
    test_df["pred_baseline"] = test_df["lag_168"].clip(lower=0)
    t_base = round(time.time() - t0, 2)

    # 2. Classical Time-Series: Holt-Winters Exponential Smoothing (rolling 24h)
    t0 = time.time()
    hw_preds = []
    for day in test_days:
        day_rows = test_df[test_df["dteday"] == day]
        first_ts = day_rows["timestamp"].min()
        # Use last 28 days strictly before the target day
        hist = df[(df["timestamp"] < first_ts) & (df["timestamp"] >= first_ts - pd.Timedelta(days=28))]["cnt"].values
        try:
            hw_model = ExponentialSmoothing(
                hist, trend="add", seasonal="add", seasonal_periods=24
            ).fit(optimized=True)
            fcst = np.clip(hw_model.forecast(len(day_rows)), 0, None)
        except Exception:
            fcst = day_rows["lag_168"].values
        hw_preds.append(pd.Series(fcst, index=day_rows.index))
    test_df["pred_holtwinters"] = pd.concat(hw_preds).sort_index()
    t_hw = round(time.time() - t0, 2)

    # 3. Feature-Based ML: Tuned LightGBM (rolling 24h retrain per test day)
    t0 = time.time()
    lgb_preds = []
    last_model = None
    for day in test_days:
        day_rows = test_df[test_df["dteday"] == day]
        first_ts = day_rows["timestamp"].min()
        hist_df = df[df["timestamp"] < first_ts]
        if best_cfg["window_days"] is not None:
            cutoff = first_ts - pd.Timedelta(days=best_cfg["window_days"])
            hist_df = hist_df[hist_df["timestamp"] >= cutoff]

        model = lgb.LGBMRegressor(
            n_estimators=250,
            max_depth=best_cfg["max_depth"],
            learning_rate=best_cfg["learning_rate"],
            random_state=42,
            verbose=-1,
        )
        model.fit(hist_df[FEATURES], hist_df["cnt"])
        fcst = np.clip(model.predict(day_rows[FEATURES]), 0, None)
        lgb_preds.append(pd.Series(fcst, index=day_rows.index))
        last_model = model
    test_df["pred_lgbm"] = pd.concat(lgb_preds).sort_index()
    t_lgb = round(time.time() - t0, 2)

    comparison = [
        {
            "model": "Baseline (Same Hour Last Week)",
            "type": "Simple Baseline",
            **eval_metrics(test_df["cnt"], test_df["pred_baseline"]),
            "runtime_sec": t_base,
            "selected": False,
        },
        {
            "model": "Holt-Winters (ETS, 24h Seasonal)",
            "type": "Classical Time-Series",
            **eval_metrics(test_df["cnt"], test_df["pred_holtwinters"]),
            "runtime_sec": t_hw,
            "selected": False,
        },
        {
            "model": "Tuned LightGBM",
            "type": "Feature-Based ML",
            **eval_metrics(test_df["cnt"], test_df["pred_lgbm"]),
            "runtime_sec": t_lgb,
            "selected": True,
        },
    ]

    return test_df, comparison, last_model


def main():
    df = pd.read_parquet("artifacts/processed_data.parquet")

    print("1/2 Running hyperparameter & window tuning on Validation set...")
    tuning_results, best_cfg = run_tuning(df)
    print(f"    Best config: {best_cfg['name']}")

    print("2/2 Running rolling 24-hour-ahead forecasts on 28-day Test set...")
    test_df, comparison, final_model = run_rolling_test(df, best_cfg)

    os.makedirs("artifacts", exist_ok=True)
    test_df.to_parquet("artifacts/test_predictions.parquet", index=False)
    with open("artifacts/tuning_results.json", "w") as f:
        json.dump(tuning_results, f, indent=2)
    with open("artifacts/model_comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)
    joblib.dump({"model": final_model, "features": FEATURES, "best_cfg": best_cfg}, "artifacts/best_model.joblib")

    print("\n--- 28-Day Rolling Test Results ---")
    for row in comparison:
        star = " [SELECTED]" if row["selected"] else ""
        print(f"  {row['model']:35s} | MAE: {row['mae']:6.2f} | RMSE: {row['rmse']:6.2f} | Time: {row['runtime_sec']:5.2f}s{star}")


if __name__ == "__main__":
    main()