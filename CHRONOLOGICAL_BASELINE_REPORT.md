# Task 2 Report: Build Chronological Baseline

## 1. Objective

Build a simple baseline forecast and evaluate it using a chronological validation split.

## 2. Data

- Source: Simulated data generated using Python.
- Date range: 2025-01-01 to 2025-12-31.
- Number of observations: 365.
- Target variable: Daily demand.

## 3. Method

- Baseline method: Seasonal Naive.
- Prediction method: Demand from 7 days earlier (7-day lag).
- Training observations: 286.
- Validation observations: 72.
- Validation split: Chronological 80/20.

## 4. Validation Results

| Metric | Result |
|---|---:|
| MAE | 5.569 |
| RMSE | 6.959 |

## 5. Assumptions and Decisions

- Used simulated data instead of real business data.
- Assumed demand is recorded daily.
- Assumed weekly demand patterns repeat.
- Used a 7-day lag for baseline predictions.
- Preserved chronological order during validation.

## 6. Validation Evidence

The following files were generated:

- outputs/baseline_forecast.csv
- outputs/baseline_validation_metrics.csv
- outputs/baseline_validation_plot.png

## 7. Limitations

- Simulated data may not represent real-world demand.
- Holidays and unexpected events are not included.
- Weekly demand patterns may change over time.
- The baseline uses only historical demand from seven days earlier.

## 8. Conclusion

The chronological baseline was successfully implemented and validated using simulated daily demand data.

The model achieved an MAE of 5.569 and an RMSE of 6.959 on the validation dataset.