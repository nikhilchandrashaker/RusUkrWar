"""
modeling.py

Two model families:
1. War Phase Detection - PCA + KMeans/GMM clustering over weekly loss-rate
   features to surface distinct attrition phases automatically.
2. Forecasting - baseline moving average vs. ARIMA for near-term loss
   prediction, compared via MAE/RMSE.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import mean_absolute_error, mean_squared_error

from feature_engineering import build_feature_dataset

CLUSTER_FEATURES = [
    "weekly_tank_losses", "weekly_aircraft_losses", "weekly_personnel_losses",
    "weekly_artillery_losses", "weekly_vehicle_losses",
]


def detect_phases(weekly: pd.DataFrame, n_clusters: int = 3, method: str = "kmeans"):
    feats = [c for c in CLUSTER_FEATURES if c in weekly.columns]
    X = weekly[feats].fillna(0).values
    X_scaled = StandardScaler().fit_transform(X)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    if method == "gmm":
        model = GaussianMixture(n_components=n_clusters, random_state=42)
        labels = model.fit_predict(X_scaled)
    else:
        model = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
        labels = model.fit_predict(X_scaled)

    result = weekly.copy()
    result["phase"] = labels
    result["pca1"] = X_pca[:, 0]
    result["pca2"] = X_pca[:, 1]

    return result, pca


def summarize_phases(clustered: pd.DataFrame) -> pd.DataFrame:
    feats = [c for c in CLUSTER_FEATURES if c in clustered.columns]
    summary = clustered.groupby("phase")[feats].mean().round(1)
    summary["weeks_in_phase"] = clustered.groupby("phase").size()
    summary["date_range"] = clustered.groupby("phase")["week"].agg(lambda s: f"{s.min().date()} to {s.max().date()}")
    return summary.reset_index()


def moving_average_forecast(series: pd.Series, window: int = 7, horizon: int = 30):
    last_avg = series.tail(window).mean()
    return pd.Series([last_avg] * horizon)


def arima_forecast(series: pd.Series, horizon: int = 30, order=(2, 1, 2)):
    from statsmodels.tsa.arima.model import ARIMA
    model = ARIMA(series.values, order=order)
    fitted = model.fit()
    forecast = fitted.forecast(steps=horizon)
    return pd.Series(forecast)


def backtest_models(daily: pd.DataFrame, col: str = "tank", test_size: int = 30):
    series = daily[col].fillna(0).reset_index(drop=True)
    train, test = series.iloc[:-test_size], series.iloc[-test_size:]

    ma_pred = moving_average_forecast(train, window=7, horizon=test_size)
    try:
        arima_pred = arima_forecast(train, horizon=test_size)
    except Exception as e:
        arima_pred = pd.Series([np.nan] * test_size)

    results = []
    for name, pred in [("Moving Average", ma_pred), ("ARIMA", arima_pred)]:
        pred = pd.Series(pred).reset_index(drop=True)
        if pred.isna().all():
            continue
        mae = mean_absolute_error(test.values, pred.values)
        rmse = np.sqrt(mean_squared_error(test.values, pred.values))
        results.append({"model": name, "MAE": round(mae, 2), "RMSE": round(rmse, 2)})

    return pd.DataFrame(results)


if __name__ == "__main__":
    daily, weekly = build_feature_dataset(save=False)

    clustered, pca = detect_phases(weekly, n_clusters=3)
    print("=== Phase summary ===")
    print(summarize_phases(clustered))

    print("\n=== Forecast backtest (tanks, last 30 days) ===")
    print(backtest_models(daily, col="tank", test_size=30))
