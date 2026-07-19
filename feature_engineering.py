"""
feature_engineering.py

Builds weekly-aggregated features and the custom Attrition Score used
by the phase-detection (clustering) and forecasting models.
"""

import pandas as pd
from pathlib import Path

from data_pipeline import build_processed_datasets, PROCESSED_DIR

ATTRITION_WEIGHTS = {
    "personnel_loss": 1.0,
    "tank": 2.0,
    "APC": 1.5,
    "aircraft": 3.0,
}


def add_attrition_score(daily: pd.DataFrame) -> pd.DataFrame:
    df = daily.copy()
    df["attrition_score"] = 0.0
    for col, weight in ATTRITION_WEIGHTS.items():
        if col in df.columns:
            df["attrition_score"] += weight * df[col].fillna(0)
    return df


def add_rolling_features(daily: pd.DataFrame, cols, window=7) -> pd.DataFrame:
    df = daily.copy()
    for c in cols:
        if c in df.columns:
            df[f"{c}_{window}day_avg"] = df[c].rolling(window, min_periods=1).mean()
    return df


def build_weekly_features(daily: pd.DataFrame) -> pd.DataFrame:
    df = daily.copy()
    df["week"] = df["date"].dt.to_period("W").apply(lambda p: p.start_time)

    weekly_cols = {
        "personnel_loss": "weekly_personnel_losses",
        "tank": "weekly_tank_losses",
        "aircraft": "weekly_aircraft_losses",
        "field artillery": "weekly_artillery_losses",
        "vehicles and fuel tanks": "weekly_vehicle_losses",
        "APC": "weekly_apc_losses",
        "drone": "weekly_drone_losses",
        "attrition_score": "weekly_attrition_score",
    }

    agg = df.groupby("week")[[c for c in weekly_cols if c in df.columns]].sum()
    agg = agg.rename(columns=weekly_cols).reset_index()
    return agg


def build_feature_dataset(save: bool = True):
    _, daily = build_processed_datasets(save=False)
    daily = add_attrition_score(daily)

    key_cols = ["personnel_loss", "tank", "aircraft", "field artillery",
                "vehicles and fuel tanks", "APC", "drone", "attrition_score"]
    daily = add_rolling_features(daily, key_cols, window=7)

    weekly = build_weekly_features(daily)

    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        daily.to_csv(PROCESSED_DIR / "daily_features.csv", index=False)
        weekly.to_csv(PROCESSED_DIR / "weekly_features.csv", index=False)

    return daily, weekly


if __name__ == "__main__":
    daily, weekly = build_feature_dataset(save=True)
    print("Daily features shape:", daily.shape)
    print("Weekly features shape:", weekly.shape)
    print(weekly.tail())
