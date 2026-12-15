import streamlit as st
import matplotlib.pyplot as plt
from data.sales_generator import SKU_CATALOG, generate_sku_sales_history
from src.forecaster import DemandForecaster
from src.inventory_optimizer import calculate_inventory_plan

st.set_page_config(page_title="AI Supply Chain Demand Forecaster", page_icon="📦", layout="wide")


@st.cache_resource
def train_sku_forecaster(sku_name: str):
    df = generate_sku_sales_history(sku_name, days=365)
    forecaster = DemandForecaster(n_estimators=120)
    forecaster.fit(df)
    return df, forecaster


st.title("📦 AI Supply Chain Demand & Inventory Optimization Engine")
st.write("Modular **Retail & Operations ML** control tower forecasting SKU demand with **Time-Series Random Forest** and computing **Safety Stock & Reorder Points (ROP)**.")

# Sidebar Controls
st.sidebar.header("🏭 Warehouse & SKU Parameters")
selected_sku = st.sidebar.selectbox("Select Product SKU:", list(SKU_CATALOG.keys()))
current_stock = st.sidebar.number_input("Current Warehouse Stock (Units):", min_value=0, max_value=10000, value=950, step=50)
lead_time_days = st.sidebar.slider("Supplier Lead Time (Days):", min_value=2, max_value=21, value=7)
horizon_days = st.sidebar.slider("Forecast Horizon (Days):", min_value=14, max_value=60, value=30, step=7)
promo_boost = st.sidebar.checkbox("Simulate Weekend Promotional Campaign", value=True)

history_df, forecaster = train_sku_forecaster(selected_sku)
forecast_df = forecaster.forecast_future(history_df, horizon_days=horizon_days, promo_boost=promo_boost)
inv_plan = calculate_inventory_plan(history_df, forecast_df, current_stock=current_stock, lead_time_days=lead_time_days)

# KPI Row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Forecast Accuracy", f"{max(0, round(100 - forecaster.mape, 1))}%", f"MAE: {forecaster.mae} units")
k2.metric(f"{horizon_days}-Day Demand", f"{inv_plan['total_horizon_demand']:,} units", f"~{inv_plan['avg_daily_forecast']}/day")
k3.metric("Reorder Point (ROP)", f"{inv_plan['reorder_point']:,} units", f"Safety Stock: {inv_plan['safety_stock']}")
k4.metric("Inventory Cover", f"{inv_plan['days_of_cover']} Days", f"Stock: {current_stock}")
k5.metric("Recommended PO Qty", f"{inv_plan['recommended_order_qty']:,} units")

# Status Banner
if "CRITICAL" in inv_plan["status"]:
    st.error(f"{inv_plan['status']} — Current stock ({current_stock} units) is below Safety Stock ({inv_plan['safety_stock']} units). Place an immediate purchase order of **{inv_plan['recommended_order_qty']:,} units**!")
elif "REORDER" in inv_plan["status"]:
    st.warning(f"{inv_plan['status']} — Stock has crossed the Reorder Point ({inv_plan['reorder_point']} units). Schedule replenishment of **{inv_plan['recommended_order_qty']:,} units**.")
else:
    st.success(f"{inv_plan['status']} — Warehouse stock covers **{inv_plan['days_of_cover']} days** of projected demand.")

st.divider()

# Forecast Chart & Table
c_chart, c_table = st.columns([1.6, 1])

with c_chart:
    st.subheader(f"Historical Sales (Last 90 Days) + {horizon_days}-Day AI Forecast")
    recent_hist = history_df.tail(90)
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    ax.plot(recent_hist["Date"], recent_hist["UnitsSold"], label="Historical Daily Sales", color="#38bdf8", linewidth=1.6)
    ax.plot(forecast_df["Date"], forecast_df["ForecastUnits"], label="AI Forecasted Demand", color="#22c55e", linestyle="--", linewidth=2.0)
    ax.axhline(inv_plan["avg_daily_forecast"], color="#f59e0b", linestyle=":", label="Avg Forecast Daily Rate")
    ax.set_ylabel("Units Sold / Day")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    st.pyplot(fig)

with c_table:
    st.subheader("Daily Replenishment Schedule")
    display_df = forecast_df.copy()
    display_df["Date"] = display_df["Date"].dt.strftime("%Y-%m-%d")
    st.dataframe(display_df, height=310, use_container_width=True)
    st.download_button(
        "⬇️ Export Forecast Schedule (CSV)",
        display_df.to_csv(index=False),
        "demand_forecast_schedule.csv",
        "text/csv",
        use_container_width=True
    )

    