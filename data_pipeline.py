"""
data_pipeline.py

Shared data loading, correction-merging, and daily-loss derivation logic.
Used by both the analysis notebooks and the Streamlit dashboard so the
two never drift out of sync.
"""

import pandas as pd
import numpy as np
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

EQUIPMENT_COLS = [
    "aircraft", "helicopter", "tank", "APC", "field artillery", "MRL",
    "military auto", "fuel tank", "drone", "naval ship",
    "anti-aircraft warfare", "special equipment", "mobile SRBM system",
    "vehicles and fuel tanks", "cruise missiles", "submarines",
    "ground robotic systems",
]


def load_raw():
    personnel = pd.read_csv(RAW_DIR / "russia_losses_personnel.csv", parse_dates=["date"])
    equipment = pd.read_csv(RAW_DIR / "russia_losses_equipment.csv", parse_dates=["date"])
    corrections = pd.read_csv(RAW_DIR / "russia_losses_equipment_correction.csv", parse_dates=["date"])
    return personnel, equipment, corrections


def clean_personnel(personnel: pd.DataFrame) -> pd.DataFrame:
    df = personnel.copy()
    df = df.drop(columns=[c for c in ["personnel*"] if c in df.columns])
    df = df.sort_values("date").drop_duplicates(subset="date").reset_index(drop=True)
    df["personnel"] = pd.to_numeric(df["personnel"], errors="coerce")
    df["personnel"] = df["personnel"].ffill()
    return df


def apply_corrections(equipment: pd.DataFrame, corrections: pd.DataFrame) -> pd.DataFrame:
    """
    The corrections file contains one-off adjustments to previously reported
    cumulative totals (e.g. a category was over/under-counted on a given day
    and revised later). We add the correction deltas into the cumulative
    series from the correction date forward, so the cumulative totals stay
    internally consistent before we difference them into daily losses.
    """
    equip = equipment.copy().sort_values("date").reset_index(drop=True)
    corr = corrections.copy().sort_values("date").reset_index(drop=True)

    shared_cols = [c for c in corr.columns if c in equip.columns and c not in ("date", "day")]

    for _, row in corr.iterrows():
        mask = equip["date"] >= row["date"]
        for col in shared_cols:
            delta = row[col]
            if pd.notna(delta) and delta != 0:
                equip.loc[mask, col] = equip.loc[mask, col].astype(float) + float(delta)

    return equip


def clean_equipment(equipment: pd.DataFrame, corrections: pd.DataFrame) -> pd.DataFrame:
    df = apply_corrections(equipment, corrections)
    df = df.sort_values("date").drop_duplicates(subset="date").reset_index(drop=True)

    cols = [c for c in EQUIPMENT_COLS if c in df.columns]
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df[c] = df[c].ffill().fillna(0)
        # cumulative totals should be non-decreasing after correction;
        # clip any residual noise from correction artifacts
        df[c] = df[c].cummax()

    return df


def to_daily_losses(df: pd.DataFrame, value_cols) -> pd.DataFrame:
    """Convert cumulative columns into daily-loss columns via .diff()."""
    out = df[["date", "day"]].copy() if "day" in df.columns else df[["date"]].copy()
    for c in value_cols:
        daily = df[c].diff()
        daily.iloc[0] = df[c].iloc[0]  # first day counts as its own loss
        out[c] = daily.clip(lower=0)  # guard against residual negative noise
    return out


def build_processed_datasets(save: bool = True):
    personnel, equipment, corrections = load_raw()
    personnel = clean_personnel(personnel)
    equipment = clean_equipment(equipment, corrections)

    equip_cols = [c for c in EQUIPMENT_COLS if c in equipment.columns]

    personnel_daily = to_daily_losses(personnel, ["personnel"])
    equipment_daily = to_daily_losses(equipment, equip_cols)

    merged_cumulative = equipment.merge(personnel[["date", "personnel"]], on="date", how="outer").sort_values("date")
    merged_daily = equipment_daily.merge(
        personnel_daily[["date", "personnel"]], on="date", how="outer"
    ).sort_values("date")
    merged_daily = merged_daily.rename(columns={"personnel": "personnel_loss"})

    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        personnel.to_csv(PROCESSED_DIR / "personnel_cumulative_clean.csv", index=False)
        equipment.to_csv(PROCESSED_DIR / "equipment_cumulative_clean.csv", index=False)
        merged_cumulative.to_csv(PROCESSED_DIR / "merged_cumulative_clean.csv", index=False)
        merged_daily.to_csv(PROCESSED_DIR / "merged_daily_losses.csv", index=False)

    return merged_cumulative, merged_daily


if __name__ == "__main__":
    cum, daily = build_processed_datasets(save=True)
    print("Cumulative shape:", cum.shape)
    print("Daily shape:", daily.shape)
    print(daily.tail())
