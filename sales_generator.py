import numpy as np
import pandas as pd

SKU_CATALOG = {
    "SKU-ELEC-101 (Wireless Noise-Canceling Headphones)": {"base": 65, "trend": 0.08, "season_amp": 18, "unit_cost": 2400, "seed": 11},
    "SKU-FASH-204 (Running Sneakers - Pro Series)": {"base": 95, "trend": 0.05, "season_amp": 28, "unit_cost": 1850, "seed": 22},
    "SKU-GROC-309 (Organic Cold-Pressed Olive Oil 1L)": {"base": 140, "trend": 0.03, "season_amp": 20, "unit_cost": 650, "seed": 33},
    "SKU-HOME-412 (Smart Air Purifier Filter)": {"base": 45, "trend": 0.10, "season_amp": 15, "unit_cost": 1450, "seed": 44},
}


def generate_sku_sales_history(sku_name: str, days: int = 365) -> pd.DataFrame:
    """Generates realistic daily unit sales with weekly seasonality and promo spikes."""
    meta = SKU_CATALOG.get(sku_name, SKU_CATALOG["SKU-ELEC-101 (Wireless Noise-Canceling Headphones)"])
    np.random.seed(meta["seed"])

    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days, freq="D")
    n = len(dates)
    t = np.arange(n)

    day_of_week = dates.dayofweek
    is_weekend = (day_of_week >= 5).astype(int)
    is_promo = np.random.choice([0, 1], size=n, p=[0.88, 0.12])

    seasonal_wave = meta["season_amp"] * np.sin(2 * np.pi * t / 30.0)
    demand = (
        meta["base"]
        + (meta["trend"] * t)
        + seasonal_wave
        + (is_weekend * 14)
        + (is_promo * 32)
        + np.random.normal(0, 7, size=n)
    )
    units_sold = np.maximum(np.round(demand), 5).astype(int)

    return pd.DataFrame({
        "Date": dates,
        "DayOfWeek": day_of_week,
        "IsWeekend": is_weekend,
        "IsPromo": is_promo,
        "UnitsSold": units_sold
    })