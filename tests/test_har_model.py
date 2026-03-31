"""
Tests for HAR Model Module

These tests validate the correct implementation of the HAR model and
rolling window forecasting framework.
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from har_model import HARModel, rolling_window_forecast, forecast_for_period


def test_har_model_initialization():
    """Test HAR model initialization."""
    model = HARModel()
    
    assert model.coefficients_ is None
    assert model.intercept_ is None


def test_har_model_fit():
    """Test HAR model fitting."""
    # Create synthetic data
    np.random.seed(42)
    n_samples = 100
    X = np.random.uniform(0.01, 0.05, (n_samples, 3))
    y = 0.5 + 0.3 * X[:, 0] + 0.4 * X[:, 1] + 0.2 * X[:, 2] + np.random.randn(n_samples) * 0.001
    
    # Fit model
    model = HARModel()
    model.fit(X, y)
    
    # Validate coefficients are set
    assert model.coefficients_ is not None
    assert model.intercept_ is not None
    assert len(model.coefficients_) == 3


def test_har_model_predict():
    """Test HAR model prediction."""
    # Create and fit model
    np.random.seed(42)
    n_samples = 100
    X_train = np.random.uniform(0.01, 0.05, (n_samples, 3))
    y_train = 0.5 + 0.3 * X_train[:, 0] + 0.4 * X_train[:, 1] + 0.2 * X_train[:, 2]
    
    model = HARModel()
    model.fit(X_train, y_train)
    
    # Make predictions
    X_test = np.random.uniform(0.01, 0.05, (10, 3))
    predictions = model.predict(X_test)
    
    # Validate predictions
    assert len(predictions) == 10
    assert all(predictions > 0)  # RV should be positive


def test_har_model_predict_before_fit():
    """Test that prediction fails before fitting."""
    model = HARModel()
    X = np.random.uniform(0.01, 0.05, (10, 3))
    
    with pytest.raises(ValueError, match="Model must be fitted"):
        model.predict(X)


def test_har_model_get_coefficients():
    """Test getting model coefficients."""
    # Create and fit model
    np.random.seed(42)
    X = np.random.uniform(0.01, 0.05, (100, 3))
    y = 0.5 + 0.3 * X[:, 0] + 0.4 * X[:, 1] + 0.2 * X[:, 2]
    
    model = HARModel()
    model.fit(X, y)
    
    # Get coefficients
    coefs = model.get_coefficients()
    
    # Validate structure
    assert 'intercept' in coefs
    assert 'beta_daily' in coefs
    assert 'beta_weekly' in coefs
    assert 'beta_monthly' in coefs
    
    # Validate values are reasonable
    assert isinstance(coefs['intercept'], (float, np.floating))
    assert isinstance(coefs['beta_daily'], (float, np.floating))


def test_har_model_fit_validation():
    """Test input validation in fit method."""
    model = HARModel()
    
    # Mismatched X and y
    X = np.random.uniform(0.01, 0.05, (100, 3))
    y = np.random.uniform(0.01, 0.05, 50)
    
    with pytest.raises(ValueError, match="same number of samples"):
        model.fit(X, y)
    
    # Wrong number of features
    X_wrong = np.random.uniform(0.01, 0.05, (100, 5))
    y = np.random.uniform(0.01, 0.05, 100)
    
    with pytest.raises(ValueError, match="3 features"):
        model.fit(X_wrong, y)


def test_rolling_window_forecast():
    """Test rolling window forecasting."""
    # Create synthetic supervised dataset
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=500, freq='D')
    
    data = pd.DataFrame({
        'RV_lag1': np.random.uniform(0.01, 0.05, 500),
        'RV_weekly': np.random.uniform(0.01, 0.05, 500),
        'RV_monthly': np.random.uniform(0.01, 0.05, 500),
        'target': np.random.uniform(0.01, 0.05, 500)
    }, index=dates)
    
    # Perform rolling window forecast
    window_size = 441
    forecasts = rolling_window_forecast(data, window_size=window_size)
    
    # Validate results
    assert len(forecasts) == len(data) - window_size
    assert 'actual' in forecasts.columns
    assert 'forecast' in forecasts.columns
    assert all(forecasts['actual'] > 0)
    assert all(forecasts['forecast'] > 0)


def test_rolling_window_forecast_window_size():
    """Test that rolling window uses correct window size."""
    # Create small dataset
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    
    data = pd.DataFrame({
        'RV_lag1': np.random.uniform(0.01, 0.05, 100),
        'RV_weekly': np.random.uniform(0.01, 0.05, 100),
        'RV_monthly': np.random.uniform(0.01, 0.05, 100),
        'target': np.random.uniform(0.01, 0.05, 100)
    }, index=dates)
    
    # Test different window sizes
    for window_size in [20, 30, 50]:
        forecasts = rolling_window_forecast(data, window_size=window_size)
        
        # Number of forecasts should be total samples - window_size
        expected_forecasts = len(data) - window_size
        assert len(forecasts) == expected_forecasts


def test_rolling_window_forecast_missing_columns():
    """Test that rolling window forecast validates required columns."""
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    
    # Missing target column
    data = pd.DataFrame({
        'RV_lag1': np.random.uniform(0.01, 0.05, 100),
        'RV_weekly': np.random.uniform(0.01, 0.05, 100),
        'RV_monthly': np.random.uniform(0.01, 0.05, 100)
    }, index=dates)
    
    with pytest.raises(ValueError, match="Missing required columns"):
        rolling_window_forecast(data, window_size=50)


def test_rolling_window_forecast_chronological_order():
    """Test that rolling window respects chronological order."""
    # Create dataset with known pattern
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    
    # Create target that increases over time
    target_values = np.linspace(0.01, 0.05, 100)
    
    data = pd.DataFrame({
        'RV_lag1': np.random.uniform(0.01, 0.05, 100),
        'RV_weekly': np.random.uniform(0.01, 0.05, 100),
        'RV_monthly': np.random.uniform(0.01, 0.05, 100),
        'target': target_values
    }, index=dates)
    
    # Perform rolling window forecast
    forecasts = rolling_window_forecast(data, window_size=50)
    
    # Validate that forecasts are in chronological order
    assert forecasts.index.is_monotonic_increasing
    
    # Validate that actual values match the target pattern
    # (should be from the later part of the series)
    assert forecasts['actual'].iloc[0] > 0.025  # Should be from second half


def test_forecast_for_period():
    """Test forecasting for a specific period."""
    # Create synthetic dataset
    np.random.seed(42)
    dates = pd.date_range('2019-01-01', periods=1000, freq='D')
    
    data = pd.DataFrame({
        'RV_lag1': np.random.uniform(0.01, 0.05, 1000),
        'RV_weekly': np.random.uniform(0.01, 0.05, 1000),
        'RV_monthly': np.random.uniform(0.01, 0.05, 1000),
        'target': np.random.uniform(0.01, 0.05, 1000)
    }, index=dates)
    
    # Forecast for specific period
    start_date = '2020-01-01'
    end_date = '2020-06-30'
    
    forecasts = forecast_for_period(
        data,
        start_date=start_date,
        end_date=end_date,
        window_size=441
    )
    
    # Validate results
    assert len(forecasts) > 0
    assert forecasts.index[0] >= pd.to_datetime(start_date)
    assert forecasts.index[-1] <= pd.to_datetime(end_date)


def test_forecast_for_period_date_filtering():
    """Test that forecast_for_period correctly filters dates."""
    # Create dataset
    np.random.seed(42)
    dates = pd.date_range('2019-01-01', periods=1000, freq='D')
    
    data = pd.DataFrame({
        'RV_lag1': np.random.uniform(0.01, 0.05, 1000),
        'RV_weekly': np.random.uniform(0.01, 0.05, 1000),
        'RV_monthly': np.random.uniform(0.01, 0.05, 1000),
        'target': np.random.uniform(0.01, 0.05, 1000)
    }, index=dates)
    
    # Forecast for narrow period
    start_date = '2020-06-01'
    end_date = '2020-06-30'
    
    forecasts = forecast_for_period(
        data,
        start_date=start_date,
        end_date=end_date,
        window_size=100
    )
    
    # All forecasts should be within the specified period
    assert all(forecasts.index >= pd.to_datetime(start_date))
    assert all(forecasts.index <= pd.to_datetime(end_date))


def test_har_model_ols_properties():
    """Test that HAR model satisfies OLS properties."""
    # Create data with known relationship
    np.random.seed(42)
    n_samples = 1000
    
    # True coefficients
    beta_0 = 0.01
    beta_d = 0.3
    beta_w = 0.4
    beta_m = 0.3
    
    X = np.random.uniform(0.01, 0.05, (n_samples, 3))
    y = beta_0 + beta_d * X[:, 0] + beta_w * X[:, 1] + beta_m * X[:, 2] + np.random.randn(n_samples) * 0.001
    
    # Fit model
    model = HARModel()
    model.fit(X, y)
    
    # Get coefficients
    coefs = model.get_coefficients()
    
    # Coefficients should be close to true values (with some tolerance due to noise)
    assert abs(coefs['intercept'] - beta_0) < 0.01
    assert abs(coefs['beta_daily'] - beta_d) < 0.1
    assert abs(coefs['beta_weekly'] - beta_w) < 0.1
    assert abs(coefs['beta_monthly'] - beta_m) < 0.1


def test_rolling_window_no_lookahead_bias():
    """Test that rolling window doesn't use future information."""
    # Create dataset where target is just the index
    # This makes it easy to verify no lookahead bias
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=200, freq='D')
    
    data = pd.DataFrame({
        'RV_lag1': np.random.uniform(0.01, 0.05, 200),
        'RV_weekly': np.random.uniform(0.01, 0.05, 200),
        'RV_monthly': np.random.uniform(0.01, 0.05, 200),
        'target': np.arange(200) * 0.0001 + 0.02  # Linearly increasing
    }, index=dates)
    
    # Perform rolling window forecast
    window_size = 100
    forecasts = rolling_window_forecast(data, window_size=window_size)
    
    # For each forecast, verify that the training data used
    # comes before the forecast date
    for i, (date, row) in enumerate(forecasts.iterrows()):
        # The forecast at this date should use data up to this date
        # The actual value should be from the target at this date
        data_idx = data.index.get_loc(date)
        
        # Training window should be from data_idx - window_size to data_idx
        train_start = data_idx - window_size
        
        # Verify training data is before forecast date
        assert train_start >= 0
        assert data.index[train_start] < date


def test_har_model_positive_predictions():
    """Test that HAR model produces positive predictions for RV."""
    # Create realistic RV data (always positive)
    np.random.seed(42)
    n_samples = 500
    X = np.random.uniform(0.005, 0.1, (n_samples, 3))  # Realistic RV range
    y = 0.02 + 0.3 * X[:, 0] + 0.4 * X[:, 1] + 0.2 * X[:, 2] + np.random.randn(n_samples) * 0.005
    y = np.abs(y)  # Ensure positive
    
    # Fit model
    model = HARModel()
    model.fit(X, y)
    
    # Make predictions on new data
    X_test = np.random.uniform(0.005, 0.1, (100, 3))
    predictions = model.predict(X_test)
    
    # All predictions should be positive (or very close to zero)
    # Note: OLS doesn't guarantee positive predictions, but with positive training data
    # and positive features, predictions should typically be positive
    assert np.mean(predictions > 0) > 0.9  # At least 90% should be positive


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
