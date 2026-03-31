"""
Feature Engineering Module

This module implements realized volatility (RV) computation and HAR feature engineering
following the exact methodology described in the paper.
"""

import numpy as np
import pandas as pd
from typing import Tuple


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """
    Compute log returns from price series.
    
    Parameters
    ----------
    prices : pd.Series
        Price series
        
    Returns
    -------
    pd.Series
        Log returns: ln(P_t / P_{t-1})
    """
    return np.log(prices / prices.shift(1))


def compute_daily_realized_volatility(
    intraday_df: pd.DataFrame,
    price_column: str = 'close',
    standard_n: int = 78
) -> pd.DataFrame:
    """
    Compute daily realized volatility from intraday returns.
    
    Following the paper's methodology:
    RV_t = sqrt((N/n) * sum(r_{t,i}^2))
    
    where:
    - N = 78 (standard number of 5-minute returns in a full trading day)
    - n = actual number of observed returns on day t
    - r_{t,i} = log return for interval i on day t
    
    Parameters
    ----------
    intraday_df : pd.DataFrame
        Intraday price data with datetime index
    price_column : str
        Name of price column to use (default: 'close')
    standard_n : int
        Standard number of intraday returns (default: 78 for 5-min bars in 6.5 hours)
        
    Returns
    -------
    pd.DataFrame
        DataFrame with columns: date, RV, n_returns
    """
    df = intraday_df.copy()
    
    # Compute intraday log returns
    df['log_return'] = compute_log_returns(df[price_column])
    
    # Drop NaN returns
    df = df.dropna(subset=['log_return'])
    
    # Extract date
    df['date'] = df.index.date
    
    # Group by date and compute RV
    daily_rv = []
    
    for date, group in df.groupby('date'):
        returns = group['log_return'].values
        n = len(returns)
        
        if n == 0:
            continue
        
        # Compute sum of squared returns
        sum_squared_returns = np.sum(returns ** 2)
        
        # Apply adjustment for irregular trading days
        # RV_t = sqrt((N/n) * sum(r_{t,i}^2))
        rv = np.sqrt((standard_n / n) * sum_squared_returns)
        
        daily_rv.append({
            'date': date,
            'RV': rv,
            'n_returns': n
        })
    
    rv_df = pd.DataFrame(daily_rv)
    rv_df['date'] = pd.to_datetime(rv_df['date'])
    rv_df = rv_df.set_index('date')
    
    print(f"Computed RV for {len(rv_df)} trading days")
    
    return rv_df


def compute_har_features(
    rv_series: pd.Series,
    daily_lag: int = 1,
    weekly_window: int = 5,
    monthly_window: int = 22
) -> pd.DataFrame:
    """
    Compute HAR (Heterogeneous Auto-Regressive) features.
    
    Following the paper's methodology:
    - RV_{t-1}: Daily lag
    - RV_w_{t-1}: Weekly average = (1/5) * sum(RV_{t-i} for i=1 to 5)
    - RV_m_{t-1}: Monthly average = (1/22) * sum(RV_{t-i} for i=1 to 22)
    
    Parameters
    ----------
    rv_series : pd.Series
        Daily realized volatility series with date index
    daily_lag : int
        Number of days to lag for daily feature (default: 1)
    weekly_window : int
        Window size for weekly average (default: 5)
    monthly_window : int
        Window size for monthly average (default: 22)
        
    Returns
    -------
    pd.DataFrame
        DataFrame with columns: RV, RV_lag1, RV_weekly, RV_monthly
    """
    df = pd.DataFrame({'RV': rv_series})
    
    # Daily lag: RV_{t-1}
    df['RV_lag1'] = df['RV'].shift(daily_lag)
    
    # Weekly average: (1/5) * sum(RV_{t-i} for i=1 to 5)
    # This is the average of RV from t-1 to t-5
    df['RV_weekly'] = df['RV'].shift(1).rolling(window=weekly_window, min_periods=weekly_window).mean()
    
    # Monthly average: (1/22) * sum(RV_{t-i} for i=1 to 22)
    # This is the average of RV from t-1 to t-22
    df['RV_monthly'] = df['RV'].shift(1).rolling(window=monthly_window, min_periods=monthly_window).mean()
    
    print(f"Computed HAR features for {len(df)} days")
    print(f"Non-null HAR features: {df[['RV_lag1', 'RV_weekly', 'RV_monthly']].notna().all(axis=1).sum()}")
    
    return df


def create_supervised_dataset(
    har_df: pd.DataFrame,
    forecast_horizon: int = 5
) -> pd.DataFrame:
    """
    Create supervised learning dataset for HAR model.
    
    For a given forecast horizon h, the target variable is y_t = RV_{t+h}.
    The feature vector x_t at time t consists of {1, RV_{t-1}, RV_w_{t-1}, RV_m_{t-1}}.
    
    Parameters
    ----------
    har_df : pd.DataFrame
        DataFrame with RV and HAR features
    forecast_horizon : int
        Number of days ahead to forecast (default: 5)
        
    Returns
    -------
    pd.DataFrame
        Supervised dataset with features and target
        Columns: RV_lag1, RV_weekly, RV_monthly, target
    """
    df = har_df.copy()
    
    # Create target: RV_{t+h}
    df['target'] = df['RV'].shift(-forecast_horizon)
    
    # Select features and target
    feature_cols = ['RV_lag1', 'RV_weekly', 'RV_monthly']
    supervised_df = df[feature_cols + ['target']].copy()
    
    # Drop rows with any missing values
    supervised_df = supervised_df.dropna()
    
    print(f"Created supervised dataset with {len(supervised_df)} samples for h={forecast_horizon}")
    
    return supervised_df


def handle_missing_data(df: pd.DataFrame, method: str = 'linear') -> pd.DataFrame:
    """
    Handle missing data using interpolation.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with potential missing values
    method : str
        Interpolation method (default: 'linear')
        
    Returns
    -------
    pd.DataFrame
        DataFrame with interpolated values
    """
    df_filled = df.copy()
    
    # Count missing values before
    missing_before = df_filled.isna().sum().sum()
    
    if missing_before > 0:
        # Apply linear interpolation
        df_filled = df_filled.interpolate(method=method, limit_direction='both')
        
        # Count missing values after
        missing_after = df_filled.isna().sum().sum()
        
        print(f"Interpolated {missing_before - missing_after} missing values")
    
    return df_filled


def prepare_features_and_target(
    intraday_df: pd.DataFrame,
    forecast_horizon: int = 5,
    price_column: str = 'close'
) -> pd.DataFrame:
    """
    Complete pipeline to prepare features and target from intraday data.
    
    Parameters
    ----------
    intraday_df : pd.DataFrame
        Intraday price data
    forecast_horizon : int
        Forecast horizon in days
    price_column : str
        Price column to use
        
    Returns
    -------
    pd.DataFrame
        Complete dataset ready for modeling
    """
    # Step 1: Compute daily RV
    rv_df = compute_daily_realized_volatility(intraday_df, price_column=price_column)
    
    # Step 2: Compute HAR features
    har_df = compute_har_features(rv_df['RV'])
    
    # Step 3: Handle missing data
    har_df = handle_missing_data(har_df)
    
    # Step 4: Create supervised dataset
    supervised_df = create_supervised_dataset(har_df, forecast_horizon=forecast_horizon)
    
    return supervised_df
