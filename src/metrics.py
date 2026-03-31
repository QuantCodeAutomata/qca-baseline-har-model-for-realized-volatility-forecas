"""
Metrics Module

This module implements evaluation metrics for realized volatility forecasting,
including Mean Squared Error (MSE) and Mean Absolute Percentage Error (MAPE).
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Squared Error (MSE).
    
    MSE = (1/N) * sum((y_pred - y_true)^2)
    
    Parameters
    ----------
    y_true : np.ndarray
        True values
    y_pred : np.ndarray
        Predicted values
        
    Returns
    -------
    float
        Mean Squared Error
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true and y_pred must have same length. Got {len(y_true)} and {len(y_pred)}")
    
    if len(y_true) == 0:
        raise ValueError("Cannot compute MSE on empty arrays")
    
    mse = np.mean((y_pred - y_true) ** 2)
    
    return float(mse)


def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Absolute Percentage Error (MAPE).
    
    MAPE = (100/N) * sum(|y_pred - y_true| / |y_true|)
    
    Parameters
    ----------
    y_true : np.ndarray
        True values
    y_pred : np.ndarray
        Predicted values
        
    Returns
    -------
    float
        Mean Absolute Percentage Error (in percentage)
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true and y_pred must have same length. Got {len(y_true)} and {len(y_pred)}")
    
    if len(y_true) == 0:
        raise ValueError("Cannot compute MAPE on empty arrays")
    
    # Avoid division by zero
    mask = y_true != 0
    if not mask.any():
        raise ValueError("Cannot compute MAPE when all true values are zero")
    
    # Compute MAPE only for non-zero true values
    mape = 100.0 * np.mean(np.abs((y_pred[mask] - y_true[mask]) / y_true[mask]))
    
    return float(mape)


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Root Mean Squared Error (RMSE).
    
    RMSE = sqrt(MSE)
    
    Parameters
    ----------
    y_true : np.ndarray
        True values
    y_pred : np.ndarray
        Predicted values
        
    Returns
    -------
    float
        Root Mean Squared Error
    """
    mse = mean_squared_error(y_true, y_pred)
    return float(np.sqrt(mse))


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Absolute Error (MAE).
    
    MAE = (1/N) * sum(|y_pred - y_true|)
    
    Parameters
    ----------
    y_true : np.ndarray
        True values
    y_pred : np.ndarray
        Predicted values
        
    Returns
    -------
    float
        Mean Absolute Error
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true and y_pred must have same length. Got {len(y_true)} and {len(y_pred)}")
    
    if len(y_true) == 0:
        raise ValueError("Cannot compute MAE on empty arrays")
    
    mae = np.mean(np.abs(y_pred - y_true))
    
    return float(mae)


def evaluate_forecasts(
    forecasts_df: pd.DataFrame,
    actual_col: str = 'actual',
    forecast_col: str = 'forecast',
    scale_mse: float = 1e6
) -> Dict[str, float]:
    """
    Evaluate forecast performance using multiple metrics.
    
    Parameters
    ----------
    forecasts_df : pd.DataFrame
        DataFrame with actual and forecast columns
    actual_col : str
        Name of actual values column (default: 'actual')
    forecast_col : str
        Name of forecast values column (default: 'forecast')
    scale_mse : float
        Scaling factor for MSE (default: 1e6 to match paper reporting)
        
    Returns
    -------
    Dict[str, float]
        Dictionary with metric names and values
    """
    # Extract values
    y_true = forecasts_df[actual_col].values
    y_pred = forecasts_df[forecast_col].values
    
    # Compute metrics
    mse = mean_squared_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    
    # Scale MSE for reporting (as per paper)
    mse_scaled = mse / scale_mse
    
    metrics = {
        'MSE': mse,
        'MSE_scaled': mse_scaled,
        'MAPE': mape,
        'RMSE': rmse,
        'MAE': mae,
        'n_samples': len(y_true)
    }
    
    return metrics


def print_metrics(metrics: Dict[str, float], period_name: str = "") -> None:
    """
    Print evaluation metrics in a formatted way.
    
    Parameters
    ----------
    metrics : Dict[str, float]
        Dictionary with metric names and values
    period_name : str
        Name of the evaluation period (optional)
    """
    if period_name:
        print(f"\n{'='*60}")
        print(f"Evaluation Metrics - {period_name}")
        print(f"{'='*60}")
    else:
        print(f"\n{'='*60}")
        print("Evaluation Metrics")
        print(f"{'='*60}")
    
    print(f"Number of samples: {metrics['n_samples']}")
    print(f"MSE (scaled by 1e-6): {metrics['MSE_scaled']:.4f}")
    print(f"MSE (raw): {metrics['MSE']:.8f}")
    print(f"RMSE: {metrics['RMSE']:.6f}")
    print(f"MAPE: {metrics['MAPE']:.2f}%")
    print(f"MAE: {metrics['MAE']:.6f}")
    print(f"{'='*60}\n")


def compare_with_baseline(
    metrics: Dict[str, float],
    baseline_mse: float,
    baseline_mape: float,
    period_name: str = ""
) -> None:
    """
    Compare computed metrics with baseline values from the paper.
    
    Parameters
    ----------
    metrics : Dict[str, float]
        Computed metrics
    baseline_mse : float
        Baseline MSE from paper (scaled by 1e-6)
    baseline_mape : float
        Baseline MAPE from paper (in percentage)
    period_name : str
        Name of the evaluation period
    """
    print(f"\n{'='*60}")
    print(f"Comparison with Paper Baseline - {period_name}")
    print(f"{'='*60}")
    
    mse_diff = metrics['MSE_scaled'] - baseline_mse
    mape_diff = metrics['MAPE'] - baseline_mape
    
    print(f"MSE (scaled):")
    print(f"  Computed: {metrics['MSE_scaled']:.4f}")
    print(f"  Baseline: {baseline_mse:.4f}")
    print(f"  Difference: {mse_diff:+.4f}")
    
    print(f"\nMAPE:")
    print(f"  Computed: {metrics['MAPE']:.2f}%")
    print(f"  Baseline: {baseline_mape:.2f}%")
    print(f"  Difference: {mape_diff:+.2f}%")
    
    print(f"{'='*60}\n")
