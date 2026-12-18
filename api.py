"""FastAPI backend serving the Sales & Demand Forecasting pipeline (FUTURE_ML_01)."""

import io
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.forecast_pipeline import (
    DATA_PATH,
    aggregate_weekly_sales,
    build_time_features,
    forecast_future_weeks,
    load_and_clean_data,
    train_and_evaluate,
)

app = FastAPI(title="Sales & Demand Forecaster API")
raw_df = load_and_clean_data(DATA_PATH)

static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")


class UploadForecastRequest(BaseModel):
    """Payload for forecasting a user-uploaded CSV file."""

    csv_text: str
    horizon: int = Field(default=12, ge=4, le=24)
    date_col: str | None = None
    target_col: str | None = None


def _run_forecast_response(df: pd.DataFrame, target: str, horizon: int) -> dict:
    """Aggregate, train, evaluate, and format JSON response for any cleaned DataFrame."""
    weekly = aggregate_weekly_sales(df)
    feat = build_time_features(weekly, target_col=target)
    metrics_df, best_model, best_name, _, _, _ = train_and_evaluate(feat, target_col=target)
    future_df = forecast_future_weeks(weekly, best_model, target_col=target, horizon=horizon)

    recent_feat = feat.iloc[-26:]
    rolling_vals = recent_feat["rolling_mean_4"].bfill().fillna(0).round(2).tolist()
    return {
        "best_model": best_name,
        "orders": int(len(df)),
        "target_used": target,
        "metrics": metrics_df.to_dict(orient="records"),
        "history": {
            "weeks": recent_feat["Week"].dt.strftime("%Y-%m-%d").tolist(),
            "values": recent_feat[target].round(2).tolist(),
            "rolling": rolling_vals,
        },
        "forecast": {
            "weeks": future_df["Week"].dt.strftime("%Y-%m-%d").tolist(),
            "values": future_df["Forecast"].round(2).tolist(),
        },
    }


@app.get("/")
def home():
    """Serve the minimalistic forecast dashboard."""
    return FileResponse(static_dir / "index.html")


@app.get("/api/forecast")
def get_forecast(
    category: str = Query("All"),
    target: str = Query("Quantity"),
    horizon: int = Query(12, ge=4, le=24),
):
    """Run weekly forecasting for the selected category, metric, and horizon."""
    df = raw_df if category == "All" else raw_df[raw_df["Category"] == category]
    return _run_forecast_response(df, target, horizon)


@app.post("/api/forecast/upload")
def upload_forecast(payload: UploadForecastRequest):
    """Auto-detect date & sales/quantity columns from an uploaded CSV and forecast."""
    try:
        df = pd.read_csv(io.StringIO(payload.csv_text)).drop_duplicates().copy()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc

    # Auto-detect date column
    date_candidates = [payload.date_col] if payload.date_col else ["Order Date", "Date", "date", "order_date", "Timestamp"]
    date_col = next((c for c in date_candidates if c in df.columns), None)
    if date_col is None:
        date_col = next((c for c in df.columns if "date" in c.lower()), None)
    if date_col is None:
        raise HTTPException(status_code=400, detail="CSV must include a date column (e.g., 'Order Date' or 'Date').")

    df["Order Date"] = pd.to_datetime(df[date_col], format="mixed", errors="coerce")
    df = df.dropna(subset=["Order Date"]).sort_values("Order Date").reset_index(drop=True)

    # Ensure Sales / Quantity / Profit / Order ID columns exist for the pipeline
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if "Sales" not in df.columns:
        sales_col = next((c for c in df.columns if any(k in c.lower() for k in ["sales", "revenue", "amount", "total"])), None)
        df["Sales"] = pd.to_numeric(df[sales_col], errors="coerce") if sales_col else (df[numeric_cols[0]] if numeric_cols else 0)
    if "Quantity" not in df.columns:
        qty_col = next((c for c in df.columns if any(k in c.lower() for k in ["quantity", "qty", "units", "demand"])), None)
        df["Quantity"] = pd.to_numeric(df[qty_col], errors="coerce") if qty_col else df["Sales"]
    if "Profit" not in df.columns:
        df["Profit"] = 0.0
    if "Order ID" not in df.columns:
        df["Order ID"] = range(len(df))

    target = payload.target_col if payload.target_col in ("Sales", "Quantity") else ("Quantity" if df["Quantity"].sum() > 0 else "Sales")
    if len(df) < 60:
        raise HTTPException(status_code=400, detail="Please upload at least ~60 weeks of historical data for lag-52 forecasting.")

    return _run_forecast_response(df, target, payload.horizon)
