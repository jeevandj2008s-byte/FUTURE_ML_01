# FUTURE_ML_01 — Sales & Demand Forecasting for Businesses

**Future Interns — Machine Learning Fellowship (Task 1)**  
**Author:** Jeevan DJ

## Overview
This project builds an end-to-end **Sales & Demand Forecasting** pipeline on 4 years of retail transaction data (`Sample_Superstore.csv`, **9,994 orders**, **2014–2017**). It transforms raw order records into continuous weekly time-series, engineers leak-free calendar, cyclical, lag, and rolling features, evaluates multiple regression models against a Seasonal Naive baseline, and generates a 12-week forward forecast.

---

## Project Structure
```text
FUTURE_ML_01/
├── data/
│   └── Sample_Superstore.csv
├── notebooks/
│   └── my_superstore_ml.ipynb
├── outputs/
│   ├── 01_sales_overview_and_seasonality.png
│   ├── 02_actual_vs_predicted_sales.png
│   ├── 03_model_comparison_and_residuals.png
│   ├── 04_future_12_week_forecast.png
│   ├── sales_model_metrics.csv
│   ├── demand_quantity_metrics.csv
│   └── future_12_week_forecast.csv
├── src/
│   └── forecast_pipeline.py
├── static/
│   └── index.html
├── api.py
├── requirements.txt
└── README.md
```

---

## Methodology
1. **Data Cleaning & Aggregation:** Parsed mixed date formats (`Order Date`, `Ship Date`), removed duplicates, and aggregated 9,994 orders into **209 weekly periods** (`2014-01-05` to `2017-12-31`).
2. **Time-Based Feature Engineering:**
   - Calendar & trend features (`year`, `month`, `quarter`, `week_of_year`, `trend_idx`)
   - Cyclical encodings (`month_sin`, `month_cos`, `week_sin`, `week_cos`)
   - Strictly past-shifted lag & rolling features (`lag_1`, `lag_2`, `lag_4`, `lag_8`, `lag_52`, `rolling_mean_4`, `rolling_mean_12`, `rolling_std_4`)
3. **Chronological Train/Test Split:** First 80% of weeks for training, last 20% for out-of-time testing (no random shuffling).
4. **Model Evaluation & Error Analysis:** Compared **Ridge Regression**, **Random Forest**, and **Gradient Boosting** against a **Seasonal Naive (Lag-52)** benchmark using MAE, RMSE, MAPE, and $R^2$.

---

## Results (Test Set)

### Weekly Sales ($) Forecasting
| Model | MAE ($) | RMSE ($) | MAPE (%) | R² |
|---|---:|---:|---:|---:|
| **Ridge Regression** | **5,731.14** | **7,391.27** | 44.30 | **0.1915** |
| Random Forest | 6,244.14 | 7,723.50 | **40.97** | 0.1172 |
| Gradient Boosting | 6,679.55 | 8,349.17 | 44.55 | -0.0316 |
| Seasonal Naive (Lag-52) | 7,718.50 | 9,615.38 | 55.42 | -0.3682 |

### Weekly Unit Demand (Quantity) Forecasting
| Model | MAE (Units) | RMSE (Units) | MAPE (%) | R² |
|---|---:|---:|---:|---:|
| **Ridge Regression** | **54.97** | **69.97** | **19.93** | **0.6306** |
| Random Forest | 68.77 | 89.03 | 22.49 | 0.4019 |
| Gradient Boosting | 73.53 | 89.22 | 26.17 | 0.3994 |
| Seasonal Naive (Lag-52) | 72.41 | 92.69 | 25.24 | 0.3518 |

**Key Insight:** Unit demand (quantity) is much more predictable ($R^2 = 0.6306$, MAPE $= 19.93\%$) than raw dollar revenue ($R^2 = 0.1915$) because high-ticket B2B/Technology orders create sporadic revenue spikes. Forecasting both unit demand and revenue separately gives operations teams cleaner inventory signals.

---

## Visualizations

### 1. Category Sales & Monthly Seasonality
![Sales Overview](outputs/01_sales_overview_and_seasonality.png)

### 2. Actual vs. Predicted Weekly Sales
![Actual vs Predicted](outputs/02_actual_vs_predicted_sales.png)

### 3. Model Comparison & Residual Error Analysis
![Model Comparison](outputs/03_model_comparison_and_residuals.png)

### 4. Next 12-Week Forward Sales Forecast
![Future Forecast](outputs/04_future_12_week_forecast.png)

---

## How to Run
```bash
pip install -r requirements.txt
python src/forecast_pipeline.py
```

### Launch the Interactive Web App (FastAPI + Chart.js)
```bash
python -m uvicorn api:app --reload
```
Then open `http://127.0.0.1:8000` in your browser to explore forecasts by category, switch between Unit Demand and Revenue, upload your own company CSV, or export the forecast CSV.
