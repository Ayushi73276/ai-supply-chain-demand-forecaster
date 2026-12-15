# 📦 AI Supply Chain Demand & Inventory Optimization Engine

An enterprise-grade, modular **Retail & Supply Chain Machine Learning** application built with **Python**, **Scikit-Learn**, **Pandas**, **NumPy**, **Matplotlib**, and **Streamlit**. The platform forecasts multi-SKU daily demand using lag-engineered **Random Forest Regression** and translates predictions into actionable warehouse replenishment policies (**Safety Stock**, **Reorder Point**, and **Purchase Order Quantities**).

---

## ✨ Key Capabilities
- **Time-Series Lag Feature Engineering:** Extracts `Lag-1`, `Lag-7`, `Rolling-7 Mean`, day-of-week seasonality, weekend effects, and promotional campaign flags to capture retail demand dynamics.
- **Inventory Operations Optimizer:** Computes **Safety Stock** ($Z \cdot \sigma_d \cdot \sqrt{L}$ at 95% service level), **Reorder Point (ROP)**, **Days of Inventory Cover**, and **Recommended Purchase Order (PO) Quantity**.
- **Interactive Scenario Simulation:** Simulate supplier lead times (2–21 days), current warehouse inventory levels, and upcoming weekend promotional spikes in real time.

---

## 📂 Project Architecture

```text
ai-supply-chain-demand-forecaster/
├── data/
│   ├── __init__.py             # Data package initializer
│   └── sales_generator.py      # Multi-SKU seasonal & promotional sales generator
├── src/
│   ├── __init__.py             # Core ML & operations package initializer
│   ├── forecaster.py           # Time-series lag feature builder & Random Forest forecaster
│   └── inventory_optimizer.py  # Safety Stock, Reorder Point & stockout alert engine
├── tests/
│   └── test_supply_chain.py    # Automated pytest unit tests
├── app.py                      # Interactive Supply Chain Control Tower dashboard
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
