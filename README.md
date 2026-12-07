# 🚲 Bike-Share Demand Planner with Explainable Forecasts

An operations-focused forecasting and explainability web application built on the **UCI Bike Sharing hourly dataset**. It predicts hourly bike rentals 24 hours ahead, recommends actionable station-rebalancing windows, explains every forecast in plain English using model-faithful TreeSHAP attributions, flags low-confidence days honestly, and includes a live Washington, D.C. tomorrow weather forecast extension.

- **Live Deployed App:** [Open Streamlit App](https://bike-share-planner-ynhq3q8jbqqf786yv6dv6c.streamlit.app/)
- **Demo Video (4:43):** [Watch on YouTube](https://youtu.be/cqy7Ubzu57w)
- **Explainability Write-Up:** See [`EXPLAINABILITY_WRITEUP.md`](EXPLAINABILITY_WRITEUP.md)

---

## Key Features

1. **Daily Planner & Plain-Language Explanations (Tab 1):** 24-hour predicted vs. actual chart, top 3 peak hours, concrete station-rebalancing recommendations, honest confidence banners (High / Medium / Low), and plain-English explanations that dynamically switch when changing models.
2. **Model Comparison & Tuning (Tab 2):** Strict 28-day rolling 24-hour-ahead CPU evaluation across three distinct model families plus validation tuning experiments (tree depth, learning rate, and training history window).
3. **Live Explanation Validation / What-If Check (Tab 3):** Interactive temperature and rain/snow counterfactual controls to verify that the LightGBM model moves in the exact direction claimed by the explanations.
4. **Live Tomorrow Forecast — Washington, D.C. (Tab 4):** Fetches tomorrow's real-time hourly weather for Washington, D.C. via the free Open-Meteo API and runs the trained LightGBM model and TreeSHAP explainer live.

---

## 28-Day Rolling Evaluation Results (CPU)

| Model | Category | Test MAE (bikes/hr) | Status |
| :--- | :--- | :---: | :--- |
| **Tuned LightGBM** | Gradient Boosted Trees | **35.10** (RMSE: 54.62) | ✅ Selected |
| **Same Hour Last Week** | Seasonal Naive Baseline | 68.42 (RMSE: 119.07) | Baseline |
| **Holt-Winters ETS** | Classical Time Series | 74.84 | Benchmark |

**Why Tuned LightGBM was selected:** It cuts MAE nearly in half compared to both the baseline and Holt-Winters, completes the full 28-day rolling evaluation in under 1 minute on CPU, and supports exact TreeSHAP values for faithful operator explanations.

---

## Leakage Prevention

- **Strict temporal split:** The final 28 days of the dataset are strictly held out for testing; rolling evaluation trains only on timestamps strictly before each target day.
- **24+ hour lag shifts:** All lag and rolling-average demand features are shifted by at least 24 hours so no same-day ridership leaks in.
- **Forecast-time weather inputs:** Raw actual weather is replaced with simulated day-ahead weather forecast proxies containing realistic forecast error, and explanations cite only forecast-time inputs.

---

## Project Structure

```text
bike-share-planner/
├── app/
│   └── app.py                     # Interactive 4-tab Streamlit application
├── artifacts/                     # Saved model, rolling predictions, and metrics
├── data/
│   └── hour.csv                   # UCI Bike Sharing hourly dataset
├── src/
│   ├── data_pipeline.py           # Leakage-free feature engineering & splits
│   ├── train_and_evaluate.py      # Validation tuning & 28-day rolling 3-model evaluation
│   ├── explainer.py               # TreeSHAP-to-English layer, confidence & What-If checks
│   └── live_weather.py            # Live Washington, D.C. Open-Meteo forecast helper
├── EXPLAINABILITY_WRITEUP.md      # 1-page explainability method, limitations & validation
├── requirements.txt
└── README.md
```

---

## How to Run Locally

### 1. Clone and set up the virtual environment
```powershell
git clone [https://github.com/Parkavi-veerasekar/bike-share-planner.git](https://github.com/Parkavi-veerasekar/bike-share-planner.git)
cd bike-share-planner
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the pipeline and model training *(optional — precomputed artifacts are included)*
```powershell
python src\data_pipeline.py
python src\train_and_evaluate.py
```

### 3. Launch the Streamlit app
```powershell
streamlit run app\app.py
```

Open `http://localhost:8501` in your browser.