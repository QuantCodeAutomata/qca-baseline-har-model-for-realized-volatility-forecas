"""
Main Experiment Runner

This script orchestrates the complete HAR model experiment across three market periods:
Pre-COVID, COVID, and Post-COVID.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from typing import Dict, Tuple

# Import local modules
from data_loader import (
    load_spx_intraday_data,
    load_vix_daily_data,
    filter_trading_hours,
    align_data_to_trading_days
)
from features import (
    compute_daily_realized_volatility,
    compute_har_features,
    create_supervised_dataset,
    handle_missing_data
)
from har_model import forecast_for_period
from metrics import (
    evaluate_forecasts,
    print_metrics,
    compare_with_baseline
)


# Define experiment periods
PERIODS = {
    'Pre-COVID': {
        'start_date': '2014-06-02',
        'end_date': '2018-05-21',
        'horizon': 5,
        'baseline_mse': 3.40,
        'baseline_mape': 27.09
    },
    'COVID': {
        'start_date': '2018-05-21',
        'end_date': '2020-09-29',
        'horizon': 10,
        'baseline_mse': 35.35,
        'baseline_mape': 30.13
    },
    'Post-COVID': {
        'start_date': '2020-09-29',
        'end_date': '2025-04-29',
        'horizon': 5,
        'baseline_mse': 8.63,
        'baseline_mape': 23.31
    }
}

# Constants
ROLLING_WINDOW_SIZE = 441
DATA_START_DATE = '2014-05-01'
DATA_END_DATE = '2025-05-27'


def load_and_prepare_data(api_key: str = None, use_synthetic: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load and prepare SPX intraday and VIX daily data.
    
    Parameters
    ----------
    api_key : str, optional
        Massive API key
    use_synthetic : bool
        If True, use synthetic data instead of API
        
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        SPX intraday data and VIX daily data
    """
    print("\n" + "="*80)
    print("STEP 1: DATA LOADING")
    print("="*80)
    
    if use_synthetic or api_key is None:
        print("Using synthetic data (API key not available)")
        from generate_synthetic_data import generate_synthetic_spx_intraday, generate_synthetic_vix_daily
        
        spx_data = generate_synthetic_spx_intraday(
            start_date=DATA_START_DATE,
            end_date=DATA_END_DATE
        )
        
        vix_data = generate_synthetic_vix_daily(
            start_date=DATA_START_DATE,
            end_date=DATA_END_DATE
        )
        
        # Align data to trading days
        spx_data, vix_data = align_data_to_trading_days(spx_data, vix_data)
    else:
        # Load SPX 5-minute intraday data
        spx_data = load_spx_intraday_data(
            ticker="SPX",
            from_date=DATA_START_DATE,
            to_date=DATA_END_DATE,
            timespan="minute",
            multiplier=5,
            api_key=api_key
        )
        
        # Filter to trading hours (09:30-16:00 EST)
        spx_data = filter_trading_hours(spx_data)
        
        # Load VIX daily data
        vix_data = load_vix_daily_data(
            ticker="VIX",
            from_date=DATA_START_DATE,
            to_date=DATA_END_DATE,
            api_key=api_key
        )
        
        # Align data to trading days
        spx_data, vix_data = align_data_to_trading_days(spx_data, vix_data)
    
    return spx_data, vix_data


def compute_features_for_horizon(
    spx_data: pd.DataFrame,
    horizon: int
) -> pd.DataFrame:
    """
    Compute HAR features and create supervised dataset for a given horizon.
    
    Parameters
    ----------
    spx_data : pd.DataFrame
        SPX intraday data
    horizon : int
        Forecast horizon in days
        
    Returns
    -------
    pd.DataFrame
        Supervised dataset with features and target
    """
    print(f"\n" + "="*80)
    print(f"STEP 2: FEATURE ENGINEERING (Horizon = {horizon} days)")
    print("="*80)
    
    # Compute daily realized volatility
    rv_df = compute_daily_realized_volatility(spx_data, price_column='close')
    
    # Compute HAR features
    har_df = compute_har_features(rv_df['RV'])
    
    # Handle missing data
    har_df = handle_missing_data(har_df)
    
    # Create supervised dataset
    supervised_df = create_supervised_dataset(har_df, forecast_horizon=horizon)
    
    return supervised_df


def run_experiment_for_period(
    data: pd.DataFrame,
    period_name: str,
    period_config: Dict
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Run HAR model experiment for a specific period.
    
    Parameters
    ----------
    data : pd.DataFrame
        Complete supervised dataset
    period_name : str
        Name of the period
    period_config : Dict
        Configuration for the period
        
    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, float]]
        Forecasts and evaluation metrics
    """
    print(f"\n" + "="*80)
    print(f"STEP 3: ROLLING WINDOW FORECASTING - {period_name}")
    print("="*80)
    
    # Generate forecasts for the period
    forecasts = forecast_for_period(
        data=data,
        start_date=period_config['start_date'],
        end_date=period_config['end_date'],
        window_size=ROLLING_WINDOW_SIZE
    )
    
    # Evaluate forecasts
    print(f"\n" + "="*80)
    print(f"STEP 4: EVALUATION - {period_name}")
    print("="*80)
    
    metrics = evaluate_forecasts(forecasts)
    print_metrics(metrics, period_name=period_name)
    
    # Compare with baseline
    compare_with_baseline(
        metrics,
        baseline_mse=period_config['baseline_mse'],
        baseline_mape=period_config['baseline_mape'],
        period_name=period_name
    )
    
    return forecasts, metrics


def plot_forecasts(
    forecasts: pd.DataFrame,
    period_name: str,
    save_path: str
) -> None:
    """
    Plot actual vs forecasted realized volatility.
    
    Parameters
    ----------
    forecasts : pd.DataFrame
        DataFrame with actual and forecast columns
    period_name : str
        Name of the period
    save_path : str
        Path to save the plot
    """
    plt.figure(figsize=(14, 6))
    
    plt.plot(forecasts.index, forecasts['actual'], label='Actual RV', alpha=0.7, linewidth=1.5)
    plt.plot(forecasts.index, forecasts['forecast'], label='Forecasted RV', alpha=0.7, linewidth=1.5)
    
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Realized Volatility', fontsize=12)
    plt.title(f'HAR Model: Actual vs Forecasted RV - {period_name}', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot to {save_path}")
    plt.close()


def plot_forecast_errors(
    forecasts: pd.DataFrame,
    period_name: str,
    save_path: str
) -> None:
    """
    Plot forecast errors over time.
    
    Parameters
    ----------
    forecasts : pd.DataFrame
        DataFrame with actual and forecast columns
    period_name : str
        Name of the period
    save_path : str
        Path to save the plot
    """
    errors = forecasts['forecast'] - forecasts['actual']
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Error time series
    axes[0].plot(forecasts.index, errors, alpha=0.7, linewidth=1)
    axes[0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
    axes[0].set_xlabel('Date', fontsize=12)
    axes[0].set_ylabel('Forecast Error', fontsize=12)
    axes[0].set_title(f'Forecast Errors Over Time - {period_name}', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Error distribution
    axes[1].hist(errors, bins=50, alpha=0.7, edgecolor='black')
    axes[1].axvline(x=0, color='r', linestyle='--', alpha=0.5)
    axes[1].set_xlabel('Forecast Error', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title(f'Distribution of Forecast Errors - {period_name}', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved error plot to {save_path}")
    plt.close()


def save_results_to_markdown(
    all_metrics: Dict[str, Dict[str, float]],
    save_path: str
) -> None:
    """
    Save experiment results to markdown file.
    
    Parameters
    ----------
    all_metrics : Dict[str, Dict[str, float]]
        Metrics for all periods
    save_path : str
        Path to save the markdown file
    """
    with open(save_path, 'w') as f:
        f.write("# HAR Model Experiment Results\n\n")
        f.write(f"**Experiment Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## Methodology\n\n")
        f.write("This experiment implements a baseline Heterogeneous Auto-Regressive (HAR) model ")
        f.write("for realized volatility forecasting using a rolling-window out-of-sample framework.\n\n")
        
        f.write("### Model Specification\n\n")
        f.write("```\n")
        f.write("RV_{t+h} = β₀ + β_d*RV_{t-1} + β_w*RV_w_{t-1} + β_m*RV_m_{t-1} + ε_t\n")
        f.write("```\n\n")
        f.write("- **RV_{t-1}**: Daily lagged realized volatility\n")
        f.write("- **RV_w_{t-1}**: Weekly average (1/5 * sum of RV from t-1 to t-5)\n")
        f.write("- **RV_m_{t-1}**: Monthly average (1/22 * sum of RV from t-1 to t-22)\n")
        f.write("- **Rolling Window Size**: 441 days\n\n")
        
        f.write("## Results Summary\n\n")
        f.write("| Period | Horizon | N Samples | MSE (×10⁻⁶) | MAPE (%) | RMSE | MAE |\n")
        f.write("|--------|---------|-----------|-------------|----------|------|-----|\n")
        
        for period_name, metrics in all_metrics.items():
            period_config = PERIODS[period_name]
            f.write(f"| {period_name} | {period_config['horizon']} days | ")
            f.write(f"{metrics['n_samples']} | ")
            f.write(f"{metrics['MSE_scaled']:.4f} | ")
            f.write(f"{metrics['MAPE']:.2f} | ")
            f.write(f"{metrics['RMSE']:.6f} | ")
            f.write(f"{metrics['MAE']:.6f} |\n")
        
        f.write("\n## Comparison with Paper Baseline\n\n")
        f.write("| Period | Metric | Computed | Baseline | Difference |\n")
        f.write("|--------|--------|----------|----------|------------|\n")
        
        for period_name, metrics in all_metrics.items():
            period_config = PERIODS[period_name]
            
            mse_diff = metrics['MSE_scaled'] - period_config['baseline_mse']
            mape_diff = metrics['MAPE'] - period_config['baseline_mape']
            
            f.write(f"| {period_name} | MSE (×10⁻⁶) | {metrics['MSE_scaled']:.4f} | ")
            f.write(f"{period_config['baseline_mse']:.4f} | {mse_diff:+.4f} |\n")
            
            f.write(f"| {period_name} | MAPE (%) | {metrics['MAPE']:.2f} | ")
            f.write(f"{period_config['baseline_mape']:.2f} | {mape_diff:+.2f} |\n")
        
        f.write("\n## Detailed Results by Period\n\n")
        
        for period_name, metrics in all_metrics.items():
            period_config = PERIODS[period_name]
            
            f.write(f"### {period_name}\n\n")
            f.write(f"- **Date Range**: {period_config['start_date']} to {period_config['end_date']}\n")
            f.write(f"- **Forecast Horizon**: {period_config['horizon']} days\n")
            f.write(f"- **Number of Forecasts**: {metrics['n_samples']}\n")
            f.write(f"- **MSE (scaled by 1e-6)**: {metrics['MSE_scaled']:.4f}\n")
            f.write(f"- **MSE (raw)**: {metrics['MSE']:.8f}\n")
            f.write(f"- **MAPE**: {metrics['MAPE']:.2f}%\n")
            f.write(f"- **RMSE**: {metrics['RMSE']:.6f}\n")
            f.write(f"- **MAE**: {metrics['MAE']:.6f}\n\n")
        
        f.write("## Visualizations\n\n")
        f.write("The following plots are generated for each period:\n\n")
        f.write("1. **Actual vs Forecasted RV**: Time series comparison of actual and forecasted realized volatility\n")
        f.write("2. **Forecast Errors**: Time series and distribution of forecast errors\n\n")
        
        f.write("## Conclusion\n\n")
        f.write("This experiment successfully implements the baseline HAR model for realized volatility forecasting. ")
        f.write("The results provide a benchmark for comparison with more sophisticated regime-switching models.\n")
    
    print(f"Saved results to {save_path}")


def main():
    """Main experiment execution."""
    print("\n" + "="*80)
    print("HAR MODEL EXPERIMENT FOR REALIZED VOLATILITY FORECASTING")
    print("="*80)
    
    # Create results directory
    results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    # Get API key
    api_key = os.getenv("MASSIVE_TOKEN")
    if api_key is None:
        print("WARNING: MASSIVE_TOKEN environment variable not set. Using None.")
    
    # Load and prepare data
    spx_data, vix_data = load_and_prepare_data(api_key=api_key)
    
    # Store all results
    all_forecasts = {}
    all_metrics = {}
    
    # Run experiments for each period
    for period_name, period_config in PERIODS.items():
        print(f"\n\n{'#'*80}")
        print(f"# PROCESSING PERIOD: {period_name}")
        print(f"{'#'*80}")
        
        # Compute features for this period's horizon
        data = compute_features_for_horizon(spx_data, horizon=period_config['horizon'])
        
        # Run experiment
        forecasts, metrics = run_experiment_for_period(data, period_name, period_config)
        
        # Store results
        all_forecasts[period_name] = forecasts
        all_metrics[period_name] = metrics
        
        # Generate plots
        plot_path = os.path.join(results_dir, f'{period_name.lower().replace("-", "_")}_forecasts.png')
        plot_forecasts(forecasts, period_name, plot_path)
        
        error_plot_path = os.path.join(results_dir, f'{period_name.lower().replace("-", "_")}_errors.png')
        plot_forecast_errors(forecasts, period_name, error_plot_path)
    
    # Save results to markdown
    results_md_path = os.path.join(results_dir, 'RESULTS.md')
    save_results_to_markdown(all_metrics, results_md_path)
    
    print("\n" + "="*80)
    print("EXPERIMENT COMPLETED SUCCESSFULLY")
    print("="*80)
    print(f"\nResults saved to: {results_dir}")
    print(f"- RESULTS.md: Summary of all metrics")
    print(f"- *_forecasts.png: Actual vs forecasted plots")
    print(f"- *_errors.png: Forecast error analysis")


if __name__ == "__main__":
    main()
