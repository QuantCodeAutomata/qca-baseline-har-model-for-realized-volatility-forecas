"""
Tests for Metrics Module

These tests validate the correct implementation of evaluation metrics
including MSE and MAPE.
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from metrics import (
    mean_squared_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
    mean_absolute_error,
    evaluate_forecasts
)


def test_mean_squared_error():
    """Test MSE calculation."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 2.1, 2.9, 4.2, 4.8])
    
    mse = mean_squared_error(y_true, y_pred)
    
    # Calculate expected MSE
    errors = y_pred - y_true
    expected_mse = np.mean(errors ** 2)
    
    assert np.isclose(mse, expected_mse)


def test_mean_squared_error_perfect_prediction():
    """Test MSE with perfect predictions."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = y_true.copy()
    
    mse = mean_squared_error(y_true, y_pred)
    
    assert np.isclose(mse, 0.0)


def test_mean_squared_error_validation():
    """Test MSE input validation."""
    # Mismatched lengths
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0])
    
    with pytest.raises(ValueError, match="same length"):
        mean_squared_error(y_true, y_pred)
    
    # Empty arrays
    y_true = np.array([])
    y_pred = np.array([])
    
    with pytest.raises(ValueError, match="empty"):
        mean_squared_error(y_true, y_pred)


def test_mean_absolute_percentage_error():
    """Test MAPE calculation."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 2.2, 2.7, 4.4, 5.5])
    
    mape = mean_absolute_percentage_error(y_true, y_pred)
    
    # Calculate expected MAPE
    expected_mape = 100.0 * np.mean(np.abs((y_pred - y_true) / y_true))
    
    assert np.isclose(mape, expected_mape)


def test_mean_absolute_percentage_error_perfect_prediction():
    """Test MAPE with perfect predictions."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = y_true.copy()
    
    mape = mean_absolute_percentage_error(y_true, y_pred)
    
    assert np.isclose(mape, 0.0)


def test_mean_absolute_percentage_error_validation():
    """Test MAPE input validation."""
    # Mismatched lengths
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0])
    
    with pytest.raises(ValueError, match="same length"):
        mean_absolute_percentage_error(y_true, y_pred)
    
    # Empty arrays
    y_true = np.array([])
    y_pred = np.array([])
    
    with pytest.raises(ValueError, match="empty"):
        mean_absolute_percentage_error(y_true, y_pred)
    
    # All zeros in y_true
    y_true = np.array([0.0, 0.0, 0.0])
    y_pred = np.array([1.0, 2.0, 3.0])
    
    with pytest.raises(ValueError, match="all true values are zero"):
        mean_absolute_percentage_error(y_true, y_pred)


def test_mean_absolute_percentage_error_with_zeros():
    """Test MAPE with some zero values in y_true."""
    y_true = np.array([1.0, 2.0, 0.0, 4.0, 5.0])
    y_pred = np.array([1.1, 2.2, 0.5, 4.4, 5.5])
    
    # Should compute MAPE only for non-zero true values
    mape = mean_absolute_percentage_error(y_true, y_pred)
    
    # Expected MAPE (excluding the zero)
    mask = y_true != 0
    expected_mape = 100.0 * np.mean(np.abs((y_pred[mask] - y_true[mask]) / y_true[mask]))
    
    assert np.isclose(mape, expected_mape)


def test_root_mean_squared_error():
    """Test RMSE calculation."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 2.1, 2.9, 4.2, 4.8])
    
    rmse = root_mean_squared_error(y_true, y_pred)
    
    # Calculate expected RMSE
    mse = np.mean((y_pred - y_true) ** 2)
    expected_rmse = np.sqrt(mse)
    
    assert np.isclose(rmse, expected_rmse)


def test_root_mean_squared_error_perfect_prediction():
    """Test RMSE with perfect predictions."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = y_true.copy()
    
    rmse = root_mean_squared_error(y_true, y_pred)
    
    assert np.isclose(rmse, 0.0)


def test_mean_absolute_error():
    """Test MAE calculation."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 2.1, 2.9, 4.2, 4.8])
    
    mae = mean_absolute_error(y_true, y_pred)
    
    # Calculate expected MAE
    expected_mae = np.mean(np.abs(y_pred - y_true))
    
    assert np.isclose(mae, expected_mae)


def test_mean_absolute_error_perfect_prediction():
    """Test MAE with perfect predictions."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = y_true.copy()
    
    mae = mean_absolute_error(y_true, y_pred)
    
    assert np.isclose(mae, 0.0)


def test_mean_absolute_error_validation():
    """Test MAE input validation."""
    # Mismatched lengths
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0])
    
    with pytest.raises(ValueError, match="same length"):
        mean_absolute_error(y_true, y_pred)
    
    # Empty arrays
    y_true = np.array([])
    y_pred = np.array([])
    
    with pytest.raises(ValueError, match="empty"):
        mean_absolute_error(y_true, y_pred)


def test_evaluate_forecasts():
    """Test comprehensive forecast evaluation."""
    # Create forecast DataFrame
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    forecasts_df = pd.DataFrame({
        'actual': np.random.uniform(0.01, 0.05, 100),
        'forecast': np.random.uniform(0.01, 0.05, 100)
    }, index=dates)
    
    # Evaluate
    metrics = evaluate_forecasts(forecasts_df)
    
    # Validate structure
    assert 'MSE' in metrics
    assert 'MSE_scaled' in metrics
    assert 'MAPE' in metrics
    assert 'RMSE' in metrics
    assert 'MAE' in metrics
    assert 'n_samples' in metrics
    
    # Validate values
    assert metrics['n_samples'] == 100
    assert metrics['MSE'] > 0
    assert metrics['MSE_scaled'] == metrics['MSE'] / 1e6
    assert metrics['MAPE'] > 0
    assert metrics['RMSE'] > 0
    assert metrics['MAE'] > 0


def test_evaluate_forecasts_scaling():
    """Test that MSE scaling works correctly."""
    dates = pd.date_range('2020-01-01', periods=10, freq='D')
    forecasts_df = pd.DataFrame({
        'actual': np.array([0.02] * 10),
        'forecast': np.array([0.03] * 10)
    }, index=dates)
    
    # Evaluate with default scaling
    metrics = evaluate_forecasts(forecasts_df, scale_mse=1e6)
    
    # MSE should be (0.03 - 0.02)^2 = 0.0001
    expected_mse = 0.0001
    assert np.isclose(metrics['MSE'], expected_mse)
    
    # Scaled MSE should be 0.0001 / 1e6 = 1e-10
    expected_mse_scaled = expected_mse / 1e6
    assert np.isclose(metrics['MSE_scaled'], expected_mse_scaled)


def test_evaluate_forecasts_custom_columns():
    """Test evaluate_forecasts with custom column names."""
    dates = pd.date_range('2020-01-01', periods=50, freq='D')
    forecasts_df = pd.DataFrame({
        'true_value': np.random.uniform(0.01, 0.05, 50),
        'predicted_value': np.random.uniform(0.01, 0.05, 50)
    }, index=dates)
    
    # Evaluate with custom column names
    metrics = evaluate_forecasts(
        forecasts_df,
        actual_col='true_value',
        forecast_col='predicted_value'
    )
    
    # Should work without errors
    assert metrics['n_samples'] == 50
    assert 'MSE' in metrics


def test_mse_mathematical_properties():
    """Test that MSE satisfies expected mathematical properties."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    
    # MSE should be 0 for perfect predictions
    mse_perfect = mean_squared_error(y_true, y_true)
    assert np.isclose(mse_perfect, 0.0)
    
    # MSE should increase with larger errors
    y_pred_small_error = y_true + 0.1
    y_pred_large_error = y_true + 1.0
    
    mse_small = mean_squared_error(y_true, y_pred_small_error)
    mse_large = mean_squared_error(y_true, y_pred_large_error)
    
    assert mse_large > mse_small
    
    # MSE should be symmetric (same for positive and negative errors of same magnitude)
    y_pred_pos = y_true + 0.5
    y_pred_neg = y_true - 0.5
    
    mse_pos = mean_squared_error(y_true, y_pred_pos)
    mse_neg = mean_squared_error(y_true, y_pred_neg)
    
    assert np.isclose(mse_pos, mse_neg)


def test_mape_mathematical_properties():
    """Test that MAPE satisfies expected mathematical properties."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    
    # MAPE should be 0 for perfect predictions
    mape_perfect = mean_absolute_percentage_error(y_true, y_true)
    assert np.isclose(mape_perfect, 0.0)
    
    # MAPE should increase with larger relative errors
    y_pred_small_error = y_true * 1.05  # 5% error
    y_pred_large_error = y_true * 1.20  # 20% error
    
    mape_small = mean_absolute_percentage_error(y_true, y_pred_small_error)
    mape_large = mean_absolute_percentage_error(y_true, y_pred_large_error)
    
    assert mape_large > mape_small
    
    # MAPE should be in percentage (0-100+ range)
    y_pred = y_true * 1.1
    mape = mean_absolute_percentage_error(y_true, y_pred)
    assert 0 <= mape <= 200  # Reasonable range for 10% error


def test_rmse_vs_mse_relationship():
    """Test that RMSE is the square root of MSE."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 2.2, 2.9, 4.3, 4.7])
    
    mse = mean_squared_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    
    assert np.isclose(rmse, np.sqrt(mse))
    assert np.isclose(rmse ** 2, mse)


def test_mae_vs_rmse_relationship():
    """Test relationship between MAE and RMSE."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 2.2, 2.9, 4.3, 4.7])
    
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    
    # RMSE should be >= MAE (due to squaring)
    assert rmse >= mae
    
    # For uniform errors, they should be equal
    y_true_uniform = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred_uniform = y_true_uniform + 0.5  # Constant error
    
    mae_uniform = mean_absolute_error(y_true_uniform, y_pred_uniform)
    rmse_uniform = root_mean_squared_error(y_true_uniform, y_pred_uniform)
    
    assert np.isclose(mae_uniform, rmse_uniform)


def test_metrics_with_realistic_rv_values():
    """Test metrics with realistic realized volatility values."""
    # Realistic RV values (typically 0.01 to 0.10)
    y_true = np.array([0.015, 0.022, 0.018, 0.035, 0.028, 0.019, 0.025])
    y_pred = np.array([0.016, 0.024, 0.017, 0.038, 0.026, 0.021, 0.024])
    
    # Compute all metrics
    mse = mean_squared_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    
    # Validate reasonable ranges
    assert 0 < mse < 0.01  # MSE should be small for good predictions
    assert 0 < mape < 50  # MAPE should be reasonable percentage
    assert 0 < rmse < 0.1  # RMSE should be in RV range
    assert 0 < mae < 0.1  # MAE should be in RV range


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
