"""Sales & Demand Forecasting Pipeline for Sample Superstore (FUTURE_ML_01).

Builds weekly sales and demand forecasts using time-based feature engineering,
evaluates multiple regression models on a chronological train/test split,
generates error analysis charts, and forecasts the next 12 weeks.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Sample_Superstore.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    """Load raw Superstore CSV, parse mixed dates, and remove exact duplicates."""
    df = pd.read_csv(csv_path, encoding="latin1")
    df = df.drop_duplicates().copy()
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="mixed")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="mixed")
    df = df.sort_values("Order Date").reset_index(drop=True)
    return df


def aggregate_weekly_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order-level records into continuous weekly time-series."""
    weekly = (
        df.set_index("Order Date")
        .resample("W-SUN")
        .agg(
            Sales=("Sales", "sum"),
            Quantity=("Quantity", "sum"),
            Profit=("Profit", "sum"),
            Orders=("Order ID", "nunique"),
        )
        .reset_index()
        .rename(columns={"Order Date": "Week"})
    )
    return weekly


def build_time_features(weekly_df: pd.DataFrame, target_col: str = "Sales") -> pd.DataFrame:
    """Create calendar, cyclical, lag, and rolling features without target leakage."""
    feat = weekly_df.copy()
    iso = feat["Week"].dt.isocalendar()

    feat["year"] = feat["Week"].dt.year
    feat["month"] = feat["Week"].dt.month
    feat["quarter"] = feat["Week"].dt.quarter
    feat["week_of_year"] = iso.week.astype(int)
    feat["trend_idx"] = np.arange(len(feat))

    # Cyclical encodings capture annual retail seasonality smoothly
    feat["month_sin"] = np.sin(2 * np.pi * feat["month"] / 12.0)
    feat["month_cos"] = np.cos(2 * np.pi * feat["month"] / 12.0)
    feat["week_sin"] = np.sin(2 * np.pi * feat["week_of_year"] / 52.0)
    feat["week_cos"] = np.cos(2 * np.pi * feat["week_of_year"] / 52.0)

    # Shifted lags & rolling statistics (strictly past observations)
    for lag in [1, 2, 4, 8, 52]:
        feat[f"lag_{lag}"] = feat[target_col].shift(lag)

    shifted = feat[target_col].shift(1)
    feat["rolling_mean_4"] = shifted.rolling(4).mean()
    feat["rolling_mean_12"] = shifted.rolling(12).mean()
    feat["rolling_std_4"] = shifted.rolling(4).std()

    return feat


FEATURE_COLS = [
    "year",
    "month",
    "quarter",
    "week_of_year",
    "trend_idx",
    "month_sin",
    "month_cos",
    "week_sin",
    "week_cos",
    "lag_1",
    "lag_2",
    "lag_4",
    "lag_8",
    "lag_52",
    "rolling_mean_4",
    "rolling_mean_12",
    "rolling_std_4",
]


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and R2."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1e-6, None))) * 100.0)
    r2 = r2_score(y_true, y_pred)
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE_%": round(mape, 2), "R2": round(r2, 4)}


def train_and_evaluate(feat_df: pd.DataFrame, target_col: str = "Sales", test_ratio: float = 0.2):
    """Chronologically split data, train models, and return metrics + test predictions."""
    model_df = feat_df.dropna(subset=FEATURE_COLS + [target_col]).reset_index(drop=True)
    split_idx = int(len(model_df) * (1 - test_ratio))

    train_df = model_df.iloc[:split_idx].copy()
    test_df = model_df.iloc[split_idx:].copy()

    X_train, y_train = train_df[FEATURE_COLS], train_df[target_col].values
    X_test, y_test = test_df[FEATURE_COLS], test_df[target_col].values

    models = {
        "Ridge Regression": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }

    results = []
    predictions = {}

    # Seasonal Naive baseline (same week previous year: lag_52)
    naive_pred = test_df["lag_52"].values
    results.append({"Model": "Seasonal Naive (Lag-52)", **evaluate_predictions(y_test, naive_pred)})
    predictions["Seasonal Naive (Lag-52)"] = naive_pred

    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        pred = np.clip(pred, 0, None)
        results.append({"Model": name, **evaluate_predictions(y_test, pred)})
        predictions[name] = pred
        trained_models[name] = model

    metrics_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    best_name = metrics_df.loc[metrics_df["Model"] != "Seasonal Naive (Lag-52)", "Model"].iloc[0]

    return metrics_df, trained_models[best_name], best_name, train_df, test_df, predictions


def forecast_future_weeks(
    weekly_df: pd.DataFrame, best_model, target_col: str = "Sales", horizon: int = 12
) -> pd.DataFrame:
    """Recursively forecast the next `horizon` weeks using the trained model."""
    history = weekly_df[["Week", target_col]].copy()

    for _ in range(horizon):
        next_week = history["Week"].iloc[-1] + pd.Timedelta(days=7)
        temp = pd.concat(
            [history, pd.DataFrame({"Week": [next_week], target_col: [np.nan]})],
            ignore_index=True,
        )
        temp_feat = build_time_features(temp, target_col=target_col)
        X_next = temp_feat.iloc[[-1]][FEATURE_COLS]
        pred_val = float(np.clip(best_model.predict(X_next)[0], 0, None))
        history = pd.concat(
            [history, pd.DataFrame({"Week": [next_week], target_col: [pred_val]})],
            ignore_index=True,
        )

    return history.iloc[-horizon:].rename(columns={target_col: "Forecast"}).reset_index(drop=True)


def generate_visualizations(
    raw_df: pd.DataFrame,
    weekly_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    best_model,
    best_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    future_df: pd.DataFrame,
) -> None:
    """Create 4 clean, high-resolution charts in outputs/."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Sales Overview & Category Seasonality
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    monthly_cat = (
        raw_df.assign(Month=raw_df["Order Date"].dt.to_period("M").dt.to_timestamp())
        .groupby(["Month", "Category"])["Sales"]
        .sum()
        .reset_index()
    )
    sns.lineplot(data=monthly_cat, x="Month", y="Sales", hue="Category", linewidth=2.2, ax=axes[0])
    axes[0].set_title("Monthly Sales by Category (2014–2017)", fontweight="bold")
    axes[0].set_ylabel("Sales ($)")
    axes[0].set_xlabel("")

    month_avg = (
        raw_df.assign(
            Year=raw_df["Order Date"].dt.year,
            Month=raw_df["Order Date"].dt.month,
        )
        .groupby(["Year", "Month"])["Sales"]
        .sum()
        .groupby("Month")
        .mean()
    )
    sns.barplot(x=month_avg.index, y=month_avg.values, color="#2563eb", ax=axes[1])
    axes[1].set_title("Average Monthly Sales Seasonality", fontweight="bold")
    axes[1].set_xlabel("Month (1 = Jan, 12 = Dec)")
    axes[1].set_ylabel("Average Monthly Sales ($)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_sales_overview_and_seasonality.png", dpi=200)
    plt.close()

    # 2. Actual vs. Predicted Weekly Sales (Test Period)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(train_df["Week"].iloc[-36:], train_df["Sales"].iloc[-36:], label="Train Actual", color="#94a3b8", linewidth=1.8)
    ax.plot(test_df["Week"], test_df["Sales"], label="Test Actual", color="#0f172a", linewidth=2.4, marker="o", markersize=4)
    ax.plot(test_df["Week"], predictions[best_name], label=f"{best_name} Forecast", color="#2563eb", linewidth=2.4, linestyle="--", marker="s", markersize=4)
    ax.axvline(test_df["Week"].iloc[0], color="#ef4444", linestyle=":", linewidth=1.5, label="Train/Test Split")
    ax.set_title(f"Weekly Sales: Actual vs. {best_name} Forecast", fontweight="bold")
    ax.set_ylabel("Weekly Sales ($)")
    ax.set_xlabel("Week")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_actual_vs_predicted_sales.png", dpi=200)
    plt.close()

    # 3. Model Comparison & Residual Error Analysis
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    sns.barplot(data=metrics_df, x="RMSE", y="Model", palette="Blues_r", hue="Model", legend=False, ax=axes[0])
    axes[0].set_title("Model Comparison (Lower RMSE = Better)", fontweight="bold")
    axes[0].set_xlabel("Root Mean Squared Error ($)")
    axes[0].set_ylabel("")

    residuals = test_df["Sales"].values - predictions[best_name]
    sns.histplot(residuals, bins=12, kde=True, color="#2563eb", ax=axes[1])
    axes[1].axvline(0, color="#ef4444", linestyle="--", linewidth=1.5)
    axes[1].set_title(f"Test Residual Error Distribution ({best_name})", fontweight="bold")
    axes[1].set_xlabel("Actual - Predicted ($)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_model_comparison_and_residuals.png", dpi=200)
    plt.close()

    # 4. Future 12-Week Sales Forecast
    fig, ax = plt.subplots(figsize=(13, 5.2))
    recent = weekly_df.iloc[-26:]
    ax.plot(recent["Week"], recent["Sales"], label="Historical Weekly Sales (Last 26 Weeks)", color="#0f172a", linewidth=2.2)
    ax.plot(future_df["Week"], future_df["Forecast"], label="Next 12-Week Forecast", color="#16a34a", linewidth=2.5, marker="o", linestyle="--")
    ax.axvline(recent["Week"].iloc[-1], color="#64748b", linestyle=":", linewidth=1.5)
    ax.set_title("12-Week Forward Sales Forecast (Q1 2018)", fontweight="bold")
    ax.set_ylabel("Weekly Sales ($)")
    ax.set_xlabel("Week")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_future_12_week_forecast.png", dpi=200)
    plt.close()


def main() -> None:
    raw_df = load_and_clean_data(DATA_PATH)
    weekly_df = aggregate_weekly_sales(raw_df)
    feat_df = build_time_features(weekly_df, target_col="Sales")

    metrics_df, best_model, best_name, train_df, test_df, predictions = train_and_evaluate(
        feat_df, target_col="Sales", test_ratio=0.2
    )
    future_df = forecast_future_weeks(weekly_df, best_model, target_col="Sales", horizon=12)

    # Also evaluate Quantity (Unit Demand) forecasting
    qty_feat_df = build_time_features(weekly_df, target_col="Quantity")
    qty_metrics, _, qty_best_name, _, _, _ = train_and_evaluate(
        qty_feat_df, target_col="Quantity", test_ratio=0.2
    )

    generate_visualizations(
        raw_df, weekly_df, metrics_df, best_model, best_name, train_df, test_df, predictions, future_df
    )

    metrics_df.to_csv(OUTPUT_DIR / "sales_model_metrics.csv", index=False)
    qty_metrics.to_csv(OUTPUT_DIR / "demand_quantity_metrics.csv", index=False)
    future_df.to_csv(OUTPUT_DIR / "future_12_week_forecast.csv", index=False)

    print("=== Dataset Summary ===")
    print(f"Rows: {len(raw_df)} | Weekly periods: {len(weekly_df)} ({weekly_df['Week'].min().date()} to {weekly_df['Week'].max().date()})")
    print("\n=== Sales Forecasting Model Comparison (Test Set) ===")
    print(metrics_df.to_string(index=False))
    print(f"\nBest Sales Model: {best_name}")
    print("\n=== Unit Demand (Quantity) Forecasting Comparison ===")
    print(qty_metrics.to_string(index=False))
    print(f"\nBest Demand Model: {qty_best_name}")
    print("\n=== Next 12-Week Sales Forecast ===")
    print(future_df.to_string(index=False))


if __name__ == "__main__":
    main()
