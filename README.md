# Attrition Dynamics: Modeling Military Equipment Losses During the Russia–Ukraine War

A data science project analyzing publicly reported Russian personnel and equipment losses during the Russia–Ukraine war, using time series analysis, unsupervised learning, and forecasting to uncover attrition phases and trends.

> **Problem statement:** Understanding modern warfare attrition through data science.

## Core Question

How did the pattern of military losses evolve over time, and can we identify phases, turning points, and future attrition trends using data science?

## Dataset

Source files (self-reported daily cumulative loss figures, currently through Day 1607 / July 19, 2026):

| File | Description |
|---|---|
| `data/raw/russia_losses_personnel.csv` | Daily cumulative personnel losses and POW counts |
| `data/raw/russia_losses_equipment.csv` | Daily cumulative equipment losses across 19 categories (aircraft, helicopters, tanks, APCs, field artillery, MRLs, military autos, fuel tanks, drones, naval ships, anti-aircraft systems, special equipment, mobile SRBM systems, cruise missiles, submarines, ground robotic systems, etc.) |
| `data/raw/russia_losses_equipment_correction.csv` | Retroactive corrections applied to previously reported equipment figures |

**Note:** All figures are cumulative and self-reported by one side of the conflict; they represent claimed losses, not independently verified figures. This is addressed explicitly in the Methodology page of the dashboard and in the final report.

## Skills Demonstrated

- ✔ Data cleaning & reconciliation (correction file merging)
- ✔ Time series analysis
- ✔ Feature engineering
- ✔ Machine learning (clustering, regression)
- ✔ Unsupervised learning / phase detection
- ✔ Forecasting (Moving Average, ARIMA)
- ✔ Interactive dashboard development (Streamlit + Plotly)

## Project Structure

```
Military-Attrition-Analysis/
│
├── data/
│   ├── raw/                            # Original CSVs, untouched
│   └── processed/                      # Cleaned + feature-engineered outputs
│       ├── personnel_cumulative_clean.csv
│       ├── equipment_cumulative_clean.csv
│       ├── merged_cumulative_clean.csv
│       ├── merged_daily_losses.csv
│       ├── daily_features.csv
│       └── weekly_features.csv
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb          # Load, merge corrections, diff to daily losses
│   ├── 02_exploratory_analysis.ipynb   # Trend charts, category ranking, Z-score spikes
│   ├── 03_feature_engineering.ipynb    # Rolling averages, weekly rollups, Attrition Score
│   └── 04_modeling.ipynb               # PCA+clustering phase detection, MA/ARIMA forecasting
│
├── dashboard/
│   ├── app.py                          # Streamlit application (7 pages)
│   ├── data_pipeline.py                # Shared cleaning/loading logic
│   ├── feature_engineering.py          # Shared feature-building logic
│   └── modeling.py                     # Shared clustering + forecasting logic
│
├── models/                             # (reserved for serialized trained models)
├── reports/                            # (reserved for generated PDF report + figures)
├── requirements.txt
└── README.md
```

The notebooks and the dashboard both import from `dashboard/data_pipeline.py`,
`dashboard/feature_engineering.py`, and `dashboard/modeling.py`, so cleaning
logic only lives in one place and the two never drift out of sync.

## Running It

```bash
pip install -r requirements.txt

# Regenerate processed data + features from raw CSVs
python dashboard/data_pipeline.py
python dashboard/feature_engineering.py

# Explore the analysis notebooks
jupyter notebook notebooks/

# Launch the dashboard
streamlit run dashboard/app.py
```

## Dashboard Pages

- **Executive Overview** — headline cards (total personnel/equipment losses, average daily losses, highest-attrition day, most-lost category) plus a rolling attrition score chart.
- **War Timeline Explorer** — date-range and category filters over daily, cumulative, and 7-day-average losses.
- **Attrition Analysis** — daily loss *rates* by period (early/mid/recent war), spike detection via Z-score.
- **War Phase Detection** — PCA + KMeans/GMM clustering over weekly loss-rate features, with an adjustable number of phases.
- **Equipment Loss Comparison** — stacked area chart of weekly category composition, plus total-losses bar chart.
- **Predictive Modeling** — Moving Average vs. ARIMA forecasts with a live backtest (MAE/RMSE) on the last 30 days.
- **Methodology** — data provenance, the Attrition Score formula, and limitations, kept in-app rather than only in this README.

## Feature Engineering

Weekly rollups (`weekly_tank_losses`, `weekly_aircraft_losses`, `weekly_personnel_losses`,
`weekly_artillery_losses`, `weekly_vehicle_losses`, etc.) feed the clustering model.
Daily 7-day rolling averages feed the trend charts and forecasting backtests.

Custom **Attrition Score**:

```
Attrition Score = Personnel Loss + 2×(Tanks) + 1.5×(APC) + 3×(Aircraft)
```

Weights are a rough proxy for relative strategic/replacement cost — documented
explicitly (in `dashboard/feature_engineering.py` and the dashboard's
Methodology page) so it isn't mistaken for a claim about the relative value of
losses.

## Modeling Summary

- **Phase Detection:** StandardScaler → PCA(2) → KMeans or GMM on weekly loss-rate features. `modeling.summarize_phases()` returns per-phase mean loss rates, week counts, and date ranges.
- **Forecasting:** `moving_average_forecast()` (7-day baseline) vs. `arima_forecast()` (ARIMA(2,1,2)), compared via `backtest_models()` on the trailing 30 days using MAE/RMSE. Random Forest / XGBoost / Prophet are natural next steps (see the note at the end of `04_modeling.ipynb`).
- **Explainability (planned):** SHAP requires a supervised target — the recommended next step is a binary "high-loss day" classifier (top-quartile `attrition_score`) rather than bolting SHAP onto the continuous ARIMA forecast. Scoped as a follow-up, not yet implemented.

## Methodology Notes & Limitations

- Source data is cumulative and requires `.diff()` to derive daily losses; the `_correction.csv` file is merged in **before** differencing so retroactive revisions don't appear as artificial spikes or negative values.
- Figures come from one party to the conflict and are not independently verified — treated as a directional/relative indicator of attrition intensity, not an authoritative casualty count.
- Some equipment columns are sparsely populated in early periods (categories added later in the war); handled via explicit documentation rather than imputation.

## Optional Extensions

- Geographic/front-line data to relate territorial change to attrition.
- News sentiment analysis (media attention vs. reported losses).
- Loss Cost Index (approximate replacement cost × units lost) as a strategic-value-weighted alternative to raw unit counts.

## License

Analysis code is provided under the MIT License. Underlying loss data belongs to its original publisher and is subject to their terms of use.
