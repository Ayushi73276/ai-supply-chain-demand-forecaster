import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.sales_generator import generate_sku_sales_history
from src.forecaster import DemandForecaster
from src.inventory_optimizer import calculate_inventory_plan


def test_supply_chain_pipeline():
    df = generate_sku_sales_history("SKU-ELEC-101 (Wireless Noise-Canceling Headphones)", days=180)
    forecaster = DemandForecaster(n_estimators=50)
    forecaster.fit(df)

    future_df = forecaster.forecast_future(df, horizon_days=14)
    assert len(future_df) == 14
    assert (future_df["ForecastUnits"] > 0).all()

    plan = calculate_inventory_plan(df, future_df, current_stock=300, lead_time_days=5)
    assert plan["reorder_point"] >= plan["safety_stock"]
    assert isinstance(plan["status"], str)
    