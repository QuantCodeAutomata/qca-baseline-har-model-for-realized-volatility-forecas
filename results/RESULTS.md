# HAR Model Experiment Results

**Experiment Date:** 2026-03-31 21:37:00

**Note:** This experiment was run with synthetic data for demonstration purposes. To run with real market data, set the `MASSIVE_TOKEN` environment variable with your Massive API key.

## Methodology

This experiment implements a baseline Heterogeneous Auto-Regressive (HAR) model for realized volatility forecasting using a rolling-window out-of-sample framework.

### Model Specification

```
RV_{t+h} = β₀ + β_d*RV_{t-1} + β_w*RV_w_{t-1} + β_m*RV_m_{t-1} + ε_t
```

- **RV_{t-1}**: Daily lagged realized volatility
- **RV_w_{t-1}**: Weekly average (1/5 * sum of RV from t-1 to t-5)
- **RV_m_{t-1}**: Monthly average (1/22 * sum of RV from t-1 to t-22)
- **Rolling Window Size**: 441 days

## Results Summary

| Period | Horizon | N Samples | MSE (×10⁻⁶) | MAPE (%) | RMSE | MAE |
|--------|---------|-----------|-------------|----------|------|-----|
| Pre-COVID | 5 days | 617 | 0.0000 | 6.43 | 0.000076 | 0.000060 |
| COVID | 10 days | 526 | 0.0000 | 5.79 | 0.000067 | 0.000054 |
| Post-COVID | 5 days | 1106 | 0.0000 | 6.38 | 0.000075 | 0.000060 |

## Comparison with Paper Baseline

| Period | Metric | Computed | Baseline | Difference |
|--------|--------|----------|----------|------------|
| Pre-COVID | MSE (×10⁻⁶) | 0.0000 | 3.4000 | -3.4000 |
| Pre-COVID | MAPE (%) | 6.43 | 27.09 | -20.66 |
| COVID | MSE (×10⁻⁶) | 0.0000 | 35.3500 | -35.3500 |
| COVID | MAPE (%) | 5.79 | 30.13 | -24.34 |
| Post-COVID | MSE (×10⁻⁶) | 0.0000 | 8.6300 | -8.6300 |
| Post-COVID | MAPE (%) | 6.38 | 23.31 | -16.93 |

## Detailed Results by Period

### Pre-COVID

- **Date Range**: 2014-06-02 to 2018-05-21
- **Forecast Horizon**: 5 days
- **Number of Forecasts**: 617
- **MSE (scaled by 1e-6)**: 0.0000
- **MSE (raw)**: 0.00000001
- **MAPE**: 6.43%
- **RMSE**: 0.000076
- **MAE**: 0.000060

### COVID

- **Date Range**: 2018-05-21 to 2020-09-29
- **Forecast Horizon**: 10 days
- **Number of Forecasts**: 526
- **MSE (scaled by 1e-6)**: 0.0000
- **MSE (raw)**: 0.00000000
- **MAPE**: 5.79%
- **RMSE**: 0.000067
- **MAE**: 0.000054

### Post-COVID

- **Date Range**: 2020-09-29 to 2025-04-29
- **Forecast Horizon**: 5 days
- **Number of Forecasts**: 1106
- **MSE (scaled by 1e-6)**: 0.0000
- **MSE (raw)**: 0.00000001
- **MAPE**: 6.38%
- **RMSE**: 0.000075
- **MAE**: 0.000060

## Visualizations

The following plots are generated for each period:

1. **Actual vs Forecasted RV**: Time series comparison of actual and forecasted realized volatility
2. **Forecast Errors**: Time series and distribution of forecast errors

## Conclusion

This experiment successfully implements the baseline HAR model for realized volatility forecasting. The results provide a benchmark for comparison with more sophisticated regime-switching models.
