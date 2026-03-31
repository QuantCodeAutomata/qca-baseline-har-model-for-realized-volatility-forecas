# Baseline HAR Model for Realized Volatility Forecasting

This repository implements a baseline Heterogeneous Auto-Regressive (HAR) model for forecasting realized volatility (RV) of the S&P 500 Index (SPX). The implementation follows a rigorous rolling-window out-of-sample framework to evaluate forecast accuracy across three distinct market periods: Pre-COVID, COVID, and Post-COVID.

## Overview

The HAR model is a widely-used benchmark in volatility forecasting that captures the heterogeneous nature of market participants by incorporating daily, weekly, and monthly volatility components. This implementation establishes a performance baseline for comparison with more sophisticated regime-switching models.

## Research Objectives

1. Establish a performance baseline for RV forecasting using a standard HAR model
2. Quantify out-of-sample forecast accuracy (MSE and MAPE) across different market regimes
3. Provide a benchmark for testing whether regime-aware models offer superior forecasting performance

## Methodology

### Data Requirements

- **SPX Intraday Prices**: 5-minute bar closing prices from May 1, 2014, to May 27, 2025 (09:30-16:00 EST)
- **Daily VIX Index**: Daily closing values for the same period
- **Trading Calendar**: Only days with available SPX intraday data are retained

### Feature Engineering

1. **Realized Volatility (RV)**: Computed from 5-minute log returns with adjustment for irregular trading days:
   ```
   RV_t = sqrt((N/n) * sum(r_{t,i}^2))
   ```
   where N=78 (standard number of 5-min returns), n=observed returns

2. **HAR Lags**:
   - Daily: `RV_{t-1}`
   - Weekly: `RV_w_{t-1} = (1/5) * sum(RV_{t-i} for i=1 to 5)`
   - Monthly: `RV_m_{t-1} = (1/22) * sum(RV_{t-i} for i=1 to 22)`

### Rolling Window Forecasting

- **Training Window**: Fixed 441-day rolling window
- **Model**: OLS regression with HAR features
- **Forecast Equation**: `RV_{t+h} = β₀ + β_d*RV_{t-1} + β_w*RV_w_{t-1} + β_m*RV_m_{t-1} + ε_t`

### Evaluation Periods

| Period | Date Range | Forecast Horizon |
|--------|------------|------------------|
| Pre-COVID | 2014-06-02 to 2018-05-21 | 5 days |
| COVID | 2018-05-21 to 2020-09-29 | 10 days |
| Post-COVID | 2020-09-29 to 2025-04-29 | 5 days |

### Metrics

- **MSE**: Mean Squared Error (scaled by 1e-6 for reporting)
- **MAPE**: Mean Absolute Percentage Error

## Repository Structure

```
.
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # Data ingestion from Massive API
│   ├── features.py          # RV and HAR feature computation
│   ├── har_model.py         # HAR model implementation
│   ├── metrics.py           # Evaluation metrics
│   └── main.py              # Main experiment runner
├── tests/
│   ├── __init__.py
│   ├── test_data_loader.py
│   ├── test_features.py
│   ├── test_har_model.py
│   └── test_metrics.py
├── results/
│   └── RESULTS.md           # Experiment results and metrics
├── data/                    # Cached data (gitignored)
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Set your Massive API key:
```bash
export MASSIVE_TOKEN="your_api_key_here"
```

Run the experiment:
```bash
python src/main.py
```

Run tests:
```bash
pytest tests/ -v
```

## Expected Results

The experiment should reproduce baseline HAR model performance:

| Period | MAPE | MSE (×10⁻⁶) |
|--------|------|-------------|
| Pre-COVID (5-day) | ~27.09% | ~3.40 |
| COVID (10-day) | ~30.13% | ~35.35 |
| Post-COVID (5-day) | ~23.31% | ~8.63 |

## Dependencies

- numpy (1.26.4)
- pandas (2.2.2)
- scipy (1.14.1)
- scikit-learn (1.5.1)
- statsmodels (0.14.2)
- matplotlib
- seaborn
- massive
- pytest

## License

MIT License

## Citation

If you use this code in your research, please cite the original paper that established this methodology.
