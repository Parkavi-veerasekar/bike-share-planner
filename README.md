# 🚲 Bike-Share Demand Planner with Explainable Forecasts

An operations-focused forecasting and planning tool built on the **UCI Bike Sharing Dataset** (2011–2012). It produces leakage-free, rolling 24-hour-ahead hourly demand forecasts for the held-out 28-day test period and translates model behavior into plain-language explanations and rebalancing recommendations for non-technical operations staff.

## 🎥 Demo Video
- **Demo Link:** `[Paste your Loom / YouTube unlisted link here]`

## 📁 Project Structure
```text
bike-share-planner/
├── app/
│   └── app.py                  # Streamlit web application
├── artifacts/                  # Generated datasets, predictions, metrics, and saved model
├── data/
│   └── hour.csv                # UCI Bike Sharing hourly dataset
├── src/
│   ├── data_pipeline.py        # Leakage-free feature engineering & 28-day test split
│   ├── train_and_evaluate.py   # Validation tuning & 28-day rolling 3-model comparison
│   └── explainer.py            # SHAP-to-English engine, confidence check & counterfactual validator
├── EXPLAINABILITY_WRITEUP.md   # 1-page write-up of explanation method, limitations & validation
├── requirements.txt
└── README.md