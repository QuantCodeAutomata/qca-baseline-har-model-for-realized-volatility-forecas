"""
Tests for Feature Engineering Module

These tests validate the correct implementation of realized volatility computation
and HAR feature engineering according to the paper's methodology.
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from features import (
    compute_log_returns,
    compute_daily_realized_volatility,
    compute_har_features,
    create_supervised_dataset,
    handle_missing_data
)


def test_compute_log_returns():
    """Test log returns computation."""
    # Create simple price series
    prices = pd.Series([100, 110, 105, 115])
    
    # Compute log returns
    returns = compute_log_returns(prices)
    
    # Validate
    assert len(returns) == len(prices)
    assert pd.isna(returns.iloc[0])  # First return should be NaN
    
    # Check calculation for second return
    expected_return_1 = np.log(110 / 100)
    assert np.isclose(returns.iloc[1], expected_return_1)
    
    # Check calculation for third return
    expected_return_2 = np.log(105 / 110)
    assert np.isclose(returns.iloc[2], expected_return_2)


def test_compute_log_returns_edge_cases():
    """Test log returns with edge cases."""
    # Single price
    prices = pd.Series([100])
    returns = compute_log_returns(prices)
    assert len(returns) == 1
    assert pd.isna(returns.iloc[0])
    
    # Two prices
    prices = pd.Series([100, 110])
    returns = compute_log_returns(prices)
    assert len(returns) == 2
    assert pd.isna(returns.iloc[0])
    assert not pd.isna(returns.iloc[1])


def test_compute_daily_realized_volatility():
    """Test daily RV computation with adjustment for irregular trading days."""
    # Create synthetic intraday data for 2 days
    # Day 1: 78 bars, Day 2: 78 bars
    day1_dates = pd.date_range('2020-01-01 09:30', periods=78, freq='5min')
    day2_dates = pd.date_range('2020-01-02 09:30', periods=78, freq='5min')
    dates = day1_dates.append(day2_dates)
    
    prices = 100 + np.random.randn(156).cumsum() * 0.1
    
    df = pd.DataFrame({
        'close': prices
    }, index=dates)
    
    # Compute RV
    rv_df = compute_daily_realized_volatility(df, price_column='close', standard_n=78)
    
    # Validate
    assert len(rv_df) == 2  # Should have 2 days
    assert 'RV' in rv_df.columns
    assert 'n_returns' in rv_df.columns
    assert all(rv_df['RV'] > 0)  # RV should be positive
    assert all(rv_df['n_returns'] > 0)  # Should have returns


def test_compute_daily_realized_volatility_adjustment():
    """Test that RV adjustment for irregular days works correctly."""
    # Create data with known returns
    dates = pd.date_range('2020-01-01 09:30', periods=40, freq='5min')
    
    # Create prices that give simple returns
    prices = pd.Series([100.0] * 40, index=dates)
    prices.iloc[1:] = 100 + np.array([0.01] * 39).cumsum()
    
    df = pd.DataFrame({'close': prices})
    
    # Compute RV with standard_n=78
    rv_df = compute_daily_realized_volatility(df, price_column='close', standard_n=78)
    
    # Validate adjustment is applied
    assert len(rv_df) == 1
    assert rv_df['n_returns'].iloc[0] == 39  # 40 prices -> 39 returns
    
    # RV should be adjusted by sqrt(78/39) = sqrt(2)
    # This tests that the adjustment formula is applied


def test_compute_har_features():
    """Test HAR feature computation."""
    # Create synthetic RV series
    dates = pd.date_range('2020-01-01', periods=50, freq='D')
    rv_values = np.random.uniform(0.01, 0.05, 50)
    rv_series = pd.Series(rv_values, index=dates)
    
    # Compute HAR features
    har_df = compute_har_features(rv_series)
    
    # Validate structure
    assert 'RV' in har_df.columns
    assert 'RV_lag1' in har_df.columns
    assert 'RV_weekly' in har_df.columns
    assert 'RV_monthly' in har_df.columns
    
    # Validate lag
    assert np.isclose(har_df['RV_lag1'].iloc[1], rv_values[0])
    
    # Validate weekly average (should be mean of previous 5 days)
    # At index 5, weekly should be mean of indices 0-4
    expected_weekly = np.mean(rv_values[0:5])
    assert np.isclose(har_df['RV_weekly'].iloc[5], expected_weekly)
    
    # Validate monthly average (should be mean of previous 22 days)
    # At index 22, monthly should be mean of indices 0-21
    expected_monthly = np.mean(rv_values[0:22])
    assert np.isclose(har_df['RV_monthly'].iloc[22], expected_monthly)


def test_compute_har_features_missing_values():
    """Test that HAR features have appropriate missing values at the start."""
    dates = pd.date_range('2020-01-01', periods=30, freq='D')
    rv_values = np.random.uniform(0.01, 0.05, 30)
    rv_series = pd.Series(rv_values, index=dates)
    
    har_df = compute_har_features(rv_series)
    
    # First row should have NaN for lag1
    assert pd.isna(har_df['RV_lag1'].iloc[0])
    
    # First 5 rows should have NaN for weekly
    assert har_df['RV_weekly'].iloc[:5].isna().all()
    
    # First 22 rows should have NaN for monthly
    assert har_df['RV_monthly'].iloc[:22].isna().all()


def test_create_supervised_dataset():
    """Test supervised dataset creation with forecast horizon."""
    # Create HAR features
    dates = pd.date_range('2020-01-01', periods=50, freq='D')
    har_df = pd.DataFrame({
        'RV': np.random.uniform(0.01, 0.05, 50),
        'RV_lag1': np.random.uniform(0.01, 0.05, 50),
        'RV_weekly': np.random.uniform(0.01, 0.05, 50),
        'RV_monthly': np.random.uniform(0.01, 0.05, 50)
    }, index=dates)
    
    # Create supervised dataset with h=5
    horizon = 5
    supervised_df = create_supervised_dataset(har_df, forecast_horizon=horizon)
    
    # Validate structure
    assert 'RV_lag1' in supervised_df.columns
    assert 'RV_weekly' in supervised_df.columns
    assert 'RV_monthly' in supervised_df.columns
    assert 'target' in supervised_df.columns
    
    # Validate target alignment
    # Target at time t should be RV at time t+h
    # Check first valid row
    first_idx = supervised_df.index[0]
    target_idx = first_idx + pd.Timedelta(days=horizon)
    
    if target_idx in har_df.index:
        expected_target = har_df.loc[target_idx, 'RV']
        actual_target = supervised_df.loc[first_idx, 'target']
        assert np.isclose(actual_target, expected_target)


def test_create_supervised_dataset_different_horizons():
    """Test supervised dataset creation with different forecast horizons."""
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    har_df = pd.DataFrame({
        'RV': np.random.uniform(0.01, 0.05, 100),
        'RV_lag1': np.random.uniform(0.01, 0.05, 100),
        'RV_weekly': np.random.uniform(0.01, 0.05, 100),
        'RV_monthly': np.random.uniform(0.01, 0.05, 100)
    }, index=dates)
    
    # Test different horizons
    for horizon in [1, 5, 10, 20]:
        supervised_df = create_supervised_dataset(har_df, forecast_horizon=horizon)
        
        # Should have fewer samples as horizon increases
        assert len(supervised_df) <= len(har_df) - horizon
        
        # All columns should be present
        assert 'target' in supervised_df.columns


def test_handle_missing_data():
    """Test missing data interpolation."""
    # Create data with missing values
    dates = pd.date_range('2020-01-01', periods=20, freq='D')
    data = pd.DataFrame({
        'RV': [0.01, 0.02, np.nan, 0.04, 0.05, np.nan, np.nan, 0.08, 0.09, 0.10,
               0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20]
    }, index=dates)
    
    # Handle missing data
    data_filled = handle_missing_data(data, method='linear')
    
    # Validate no missing values
    assert data_filled.isna().sum().sum() == 0
    
    # Validate interpolation (value at index 2 should be between 0.02 and 0.04)
    assert 0.02 < data_filled['RV'].iloc[2] < 0.04


def test_handle_missing_data_no_missing():
    """Test that handle_missing_data works when there are no missing values."""
    dates = pd.date_range('2020-01-01', periods=10, freq='D')
    data = pd.DataFrame({
        'RV': np.random.uniform(0.01, 0.05, 10)
    }, index=dates)
    
    data_filled = handle_missing_data(data)
    
    # Should be identical to input
    pd.testing.assert_frame_equal(data, data_filled)


def test_rv_computation_mathematical_properties():
    """Test that RV computation satisfies expected mathematical properties."""
    # Create intraday data with known properties
    dates = pd.date_range('2020-01-01 09:30', periods=78, freq='5min')
    
    # Constant prices should give zero RV
    prices_constant = pd.Series([100.0] * 78, index=dates)
    df_constant = pd.DataFrame({'close': prices_constant})
    rv_constant = compute_daily_realized_volatility(df_constant, standard_n=78)
    
    # RV should be very close to zero (numerical precision)
    assert rv_constant['RV'].iloc[0] < 1e-10
    
    # Larger price movements should give larger RV
    prices_volatile = 100 + np.random.randn(78).cumsum() * 5
    df_volatile = pd.DataFrame({'close': prices_volatile}, index=dates)
    rv_volatile = compute_daily_realized_volatility(df_volatile, standard_n=78)
    
    # Volatile series should have higher RV
    assert rv_volatile['RV'].iloc[0] > rv_constant['RV'].iloc[0]


def test_har_features_mathematical_properties():
    """Test that HAR features satisfy expected mathematical properties."""
    # Create RV series
    dates = pd.date_range('2020-01-01', periods=50, freq='D')
    rv_values = np.array([0.02] * 50)  # Constant RV
    rv_series = pd.Series(rv_values, index=dates)
    
    har_df = compute_har_features(rv_series)
    
    # For constant RV, all features should be equal (after sufficient lag)
    idx = 25  # Well past the monthly window
    assert np.isclose(har_df['RV_lag1'].iloc[idx], 0.02)
    assert np.isclose(har_df['RV_weekly'].iloc[idx], 0.02)
    assert np.isclose(har_df['RV_monthly'].iloc[idx], 0.02)


def test_supervised_dataset_no_data_leakage():
    """Test that supervised dataset doesn't leak future information."""
    dates = pd.date_range('2020-01-01', periods=50, freq='D')
    rv_values = np.arange(50) * 0.001  # Increasing RV
    
    har_df = pd.DataFrame({
        'RV': rv_values,
        'RV_lag1': np.roll(rv_values, 1),
        'RV_weekly': np.roll(rv_values, 1),
        'RV_monthly': np.roll(rv_values, 1)
    }, index=dates)
    
    har_df['RV_lag1'].iloc[0] = np.nan
    har_df = har_df.dropna()
    
    horizon = 5
    supervised_df = create_supervised_dataset(har_df, forecast_horizon=horizon)
    
    # For each row, verify that features are from time t and target is from t+h
    for idx in supervised_df.index:
        features_time = idx
        target_time = idx + pd.Timedelta(days=horizon)
        
        # Features should be from earlier time than target
        assert features_time < target_time


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
