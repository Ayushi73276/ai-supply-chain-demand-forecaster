import numpy as np
import pandas as pd


def calculate_inventory_plan(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    current_stock: int,
    lead_time_days: int = 7,
    service_level_z: float = 1.65  # 95% service level
) -> dict:
    """Computes Safety Stock, Reorder Point (ROP), and stockout risk status."""
    daily_std = float(history_df["UnitsSold"].tail(60).std())
    avg_forecast_daily = float(forecast_df["ForecastUnits"].mean())
    total_30d_demand = int(forecast_df["ForecastUnits"].sum())

    safety_stock = int(np.ceil(service_level_z * daily_std * np.sqrt(lead_time_days)))
    reorder_point = int(np.ceil((avg_forecast_daily * lead_time_days) + safety_stock))
    days_of_cover = round(current_stock / max(avg_forecast_daily, 1.0), 1)
    recommended_order = max(0, (total_30d_demand + safety_stock) - current_stock)

    if current_stock <= safety_stock:
        status = "🚨 CRITICAL STOCKOUT RISK"
    elif current_stock <= reorder_point:
        status = "⚠️ REORDER TRIGGERED"
    else:
        status = "✅ HEALTHY INVENTORY"

    return {
        "avg_daily_forecast": round(avg_forecast_daily, 1),
        "total_horizon_demand": total_30d_demand,
        "safety_stock": safety_stock,
        "reorder_point": reorder_point,
        "days_of_cover": days_of_cover,
        "recommended_order_qty": recommended_order,
        "status": status
    }
