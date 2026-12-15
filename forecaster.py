import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


class DemandForecaster:
    def __init__(self, n_estimators: int = 120, random_state: int = 42):
        self.model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
        self.mae = 0.0
        self.mape = 0.0
        self.feature_cols = ["DayOfWeek", "IsWeekend", "IsPromo", "Lag_1", "Lag_7", "Rolling_7"]

    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()
        data["Lag_1"] = data["UnitsSold"].shift(1)
        data["Lag_7"] = data["UnitsSold"].shift(7)
        data["Rolling_7"] = data["UnitsSold"].shift(1).rolling(window=7).mean()
        return data.dropna().reset_index(drop=True)

    def fit(self, df: pd.DataFrame) -> None:
        feat_df = self._build_features(df)
        split_idx = int(len(feat_df) * 0.8)

        train_df = feat_df.iloc[:split_idx]
        test_df = feat_df.iloc[split_idx:]

        self.model.fit(train_df[self.feature_cols], train_df["UnitsSold"])
        preds = self.model.predict(test_df[self.feature_cols])

        self.mae = round(float(mean_absolute_error(test_df["UnitsSold"], preds)), 2)
        self.mape = round(float(np.mean(np.abs((test_df["UnitsSold"] - preds) / test_df["UnitsSold"])) * 100), 2)

        # Refit on full history before future forecasting
        self.model.fit(feat_df[self.feature_cols], feat_df["UnitsSold"])

    def forecast_future(self, df: pd.DataFrame, horizon_days: int = 30, promo_boost: bool = False) -> pd.DataFrame:
        history = list(df["UnitsSold"].values)
        last_date = pd.to_datetime(df["Date"].iloc[-1])
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")

        forecasts = []
        for idx, dt in enumerate(future_dates):
            dow = dt.dayofweek
            is_wknd = 1 if dow >= 5 else 0
            is_promo = 1 if (promo_boost and idx % 7 in [5, 6]) else 0

            row = pd.DataFrame([{
                "DayOfWeek": dow,
                "IsWeekend": is_wknd,
                "IsPromo": is_promo,
                "Lag_1": history[-1],
                "Lag_7": history[-7],
                "Rolling_7": float(np.mean(history[-7:]))
            }])

            pred_units = max(5, int(round(self.model.predict(row[self.feature_cols])[0])))
            history.append(pred_units)
            forecasts.append({"Date": dt, "ForecastUnits": pred_units, "PlannedPromo": is_promo})

        return pd.DataFrame(forecasts)
    