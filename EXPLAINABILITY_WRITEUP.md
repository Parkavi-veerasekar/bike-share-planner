# Explainability Method, Limitations & Validation

## 1. Explanation Method
Operations staff need to understand *why* a forecast is high or low before moving bikes across stations, without reading raw ML feature names or statistical plots. To achieve this, our explanation layer is **model-faithful**—it derives every explanation directly from the active model's actual behavior rather than hardcoded rules.

* **Tuned LightGBM (Exact TreeSHAP → Plain English):**
  * For any selected test day, we compute exact **TreeSHAP** values across all 24 hours using the trained LightGBM model.
  * Related technical features are summed into intuitive operator-facing groups (for example, `lag_24`, `lag_48`, `lag_168`, `lag_336`, and rolling averages are combined into **"Recent ridership trend (yesterday & past 2 weeks)"**; `fcst_temp_c` becomes **"Forecasted temperature"**).
  * **Day-level explanation:** Compares the model's predicted daily total against the historical average for that same day of the week (computed strictly from training/validation data) and lists the top 3 grouped SHAP drivers quantified in bike rentals.
  * **Top-3 peak-hour explanations:** For each of the 3 busiest predicted hours, lists the top 2 hourly SHAP drivers in bike counts alongside the forecasted weather conditions.
* **Baseline Model (Dynamic Switching):**
  * When the operator switches the model selector to **Baseline (Same Hour Last Week)**, the explanation engine switches off SHAP and explains the baseline's exact rule—stating that each hour's prediction is copied directly from 7 days prior without adjusting for weather or holidays.
* **Honest Uncertainty Signaling:**
  * Before presenting numbers, the app checks forecast-time inputs for rare or volatile conditions (public holidays, rain/snow, freezing temperatures below 2°C, extreme heat above 35°C, or winds above 35 km/h).
  * Days triggering these checks display a **Medium** or **Low** confidence banner explaining in plain language why reliability is lower, and the rebalancing recommendation advises keeping a standby van on call.
* **Zero Leakage:** Explanations only cite inputs legitimately available 24 hours in advance (calendar schedules, ≥24h lagged demand, and day-ahead weather forecast proxies).

## 2. Limitations
* **Correlated Features in SHAP:** TreeSHAP attributes credit across correlated inputs (such as temperature and season, or recent lags and day-of-week). Grouping related features reduces noise, but individual driver numbers should still be read as directional approximations rather than strict causal effects.
* **Simulated Weather Forecast Error:** Because the UCI dataset only provides observed historical weather, we simulated day-ahead weather forecast noise. In live deployment, real meteorological forecast errors (especially sudden rainstorms) can still cause abrupt demand drops.
* **Rare Events:** Public holidays (e.g., Christmas Day) and severe storms appear only a handful of times in two years of data. While our confidence banner warns operators on these days, the underlying model still has higher error on unprecedented events.

## 3. Validation of Explanations
To verify that our explanations faithfully reflect how the model actually makes decisions, we built an automated **Counterfactual Perturbation Check** (available both in `src/explainer.py` and interactively in the app's **Explanation Validation (What-If)** tab):

* **Test:** On a normal test day (`2012-12-10`), the model predicts **5,076 total rentals**. When we perturb only the cited forecast-time weather input—dropping forecasted temperature by **8°C**—the LightGBM prediction drops to **3,770 rentals** (**-1,306 bikes**).
* **Result:** The forecast moves in the exact direction and scale claimed by the explanation text, confirming that the model genuinely relies on the cited factors rather than generating disconnected text.