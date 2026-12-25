
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

DATA_FILE = DATA_DIR / "demand_data.csv"


# ==========================================
# 2. GENERATE SIMULATED DATA IF NEEDED
# ==========================================

generate_data = True

if DATA_FILE.exists():
    try:
        existing_data = pd.read_csv(DATA_FILE)

        if len(existing_data) >= 30:
            generate_data = False

    except Exception:
        generate_data = True

if generate_data:

    print("Generating 365 days of simulated demand data...")

    dates = pd.date_range(
        start="2025-01-01",
        periods=365,
        freq="D"
    )

    rng = np.random.default_rng(42)

    day_numbers = np.arange(365)

    weekly_pattern = 15 * np.sin(
        2 * np.pi * day_numbers / 7
    )

    yearly_pattern = 10 * np.sin(
        2 * np.pi * day_numbers / 365
    )

    random_noise = rng.normal(0, 5, 365)

    demand = (
        120
        + weekly_pattern
        + yearly_pattern
        + random_noise
    )

    demand = np.maximum(0, np.round(demand))

    simulated_data = pd.DataFrame({
        "date": dates,
        "demand": demand
    })

    simulated_data.to_csv(DATA_FILE, index=False)

    print("Simulated dataset created successfully.")


# ==========================================
# 3. LOAD AND VALIDATE DATA
# ==========================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_FILE)

required_columns = ["date", "demand"]

if not all(column in df.columns for column in required_columns):
    raise ValueError(
        "Dataset must contain date and demand columns."
    )

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["demand"] = pd.to_numeric(df["demand"], errors="coerce")

if df[required_columns].isna().any().any():
    raise ValueError("Dataset contains missing or invalid values.")

df = df.sort_values("date").reset_index(drop=True)

if df["date"].duplicated().any():
    raise ValueError("Duplicate dates found in dataset.")

if (df["demand"] < 0).any():
    raise ValueError("Demand cannot be negative.")

if len(df) < 30:
    raise ValueError(
        "At least 30 daily observations are required."
    )

print("Dataset validation successful.")
print("Total observations:", len(df))


# ==========================================
# 4. BUILD CHRONOLOGICAL BASELINE
# ==========================================

print("\nBuilding seasonal-naive baseline...")

# Predict demand using demand from 7 days earlier.
df["baseline_prediction"] = df["demand"].shift(7)

baseline_data = df.dropna(
    subset=["baseline_prediction"]
).copy()

# Chronological 80% training and 20% validation split.
split_index = int(len(baseline_data) * 0.80)

train_data = baseline_data.iloc[:split_index].copy()

validation_data = baseline_data.iloc[split_index:].copy()

print("Training observations:", len(train_data))
print("Validation observations:", len(validation_data))


# ==========================================
# 5. CALCULATE VALIDATION METRICS
# ==========================================

actual = validation_data["demand"].to_numpy()

predicted = validation_data["baseline_prediction"].to_numpy()

mae = mean_absolute_error(actual, predicted)

rmse = np.sqrt(
    mean_squared_error(actual, predicted)
)

print("\nBASELINE VALIDATION RESULTS")

print(f"MAE: {mae:.3f}")

print(f"RMSE: {rmse:.3f}")


# ==========================================
# 6. SAVE BASELINE FORECAST
# ==========================================

forecast_output = validation_data[
    ["date", "demand", "baseline_prediction"]
].copy()

forecast_output.rename(
    columns={
        "demand": "actual_demand",
        "baseline_prediction": "predicted_demand"
    },
    inplace=True
)

forecast_output.to_csv(
    OUTPUT_DIR / "baseline_forecast.csv",
    index=False
)

print("\nBaseline forecast saved.")


# ==========================================
# 7. SAVE VALIDATION METRICS
# ==========================================

metrics = pd.DataFrame([{
    "method": "Seasonal Naive - 7 Day Lag",
    "training_observations": len(train_data),
    "validation_observations": len(validation_data),
    "MAE": mae,
    "RMSE": rmse
}])

metrics.to_csv(
    OUTPUT_DIR / "baseline_validation_metrics.csv",
    index=False
)

print("Validation metrics saved.")


# ==========================================
# 8. CREATE VALIDATION PLOT
# ==========================================

plt.figure(figsize=(12, 6))

plt.plot(
    validation_data["date"],
    actual,
    label="Actual Demand"
)

plt.plot(
    validation_data["date"],
    predicted,
    label="Baseline Predicted Demand"
)

plt.title("Task 2 - Chronological Baseline Validation")

plt.xlabel("Date")

plt.ylabel("Demand")

plt.legend()

plt.grid(True)

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "baseline_validation_plot.png",
    dpi=300
)

plt.close()

print("Validation plot saved.")


# ==========================================
# 9. FINAL SUMMARY
# ==========================================

print("\n===================================")
print("TASK 2 COMPLETED SUCCESSFULLY")
print("===================================")

print("Method: Seasonal Naive Baseline")
print("Lag: 7 days")
print("Split: Chronological 80/20")

print(f"MAE: {mae:.3f}")
print(f"RMSE: {rmse:.3f}")

print("\nGenerated files:")

print("1. baseline_forecast.csv")
print("2. baseline_validation_metrics.csv")
print("3. baseline_validation_plot.png")

print("\nAll files are saved inside the outputs folder.")
