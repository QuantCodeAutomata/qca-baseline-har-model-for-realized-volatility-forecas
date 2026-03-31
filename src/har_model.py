"""
HAR Model Module

This module implements the Heterogeneous Auto-Regressive (HAR) model using
Ordinary Least Squares (OLS) regression with a rolling window forecasting framework.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict
from sklearn.linear_model import LinearRegression


class HARModel:
    """
    Heterogeneous Auto-Regressive (HAR) Model for Realized Volatility Forecasting.
    
    The HAR model equation:
    RV_{t+h} = β₀ + β_d*RV_{t-1} + β_w*RV_w_{t-1} + β_m*RV_m_{t-1} + ε_t
    
    where:
    - RV_{t-1}: Daily lagged RV
    - RV_w_{t-1}: Weekly average RV
    - RV_m_{t-1}: Monthly average RV
    """
    
    def __init__(self):
        """Initialize HAR model."""
        self.model = LinearRegression(fit_intercept=True)
        self.coefficients_ = None
        self.intercept_ = None
        
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'HARModel':
        """
        Fit the HAR model using OLS regression.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix with shape (n_samples, 3) containing [RV_lag1, RV_weekly, RV_monthly]
        y : np.ndarray
            Target vector with shape (n_samples,) containing RV_{t+h}
            
        Returns
        -------
        self : HARModel
            Fitted model
        """
        # Validate inputs
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"X and y must have same number of samples. Got X: {X.shape[0]}, y: {y.shape[0]}")
        
        if X.shape[1] != 3:
            raise ValueError(f"X must have 3 features (RV_lag1, RV_weekly, RV_monthly). Got {X.shape[1]}")
        
        # Fit OLS regression
        self.model.fit(X, y)
        
        # Store coefficients
        self.coefficients_ = self.model.coef_
        self.intercept_ = self.model.intercept_
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Generate forecasts using the fitted HAR model.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix with shape (n_samples, 3)
            
        Returns
        -------
        np.ndarray
            Predicted RV values with shape (n_samples,)
        """
        if self.coefficients_ is None:
            raise ValueError("Model must be fitted before making predictions")
        
        return self.model.predict(X)
    
    def get_coefficients(self) -> Dict[str, float]:
        """
        Get model coefficients.
        
        Returns
        -------
        Dict[str, float]
            Dictionary with coefficient names and values
        """
        if self.coefficients_ is None:
            raise ValueError("Model must be fitted first")
        
        return {
            'intercept': self.intercept_,
            'beta_daily': self.coefficients_[0],
            'beta_weekly': self.coefficients_[1],
            'beta_monthly': self.coefficients_[2]
        }


def rolling_window_forecast(
    data: pd.DataFrame,
    window_size: int = 441,
    feature_cols: List[str] = None,
    target_col: str = 'target',
    min_train_size: int = 441
) -> pd.DataFrame:
    """
    Perform rolling window out-of-sample forecasting with HAR model.
    
    Following the paper's methodology:
    1. Use a fixed rolling training window of 441 daily observations
    2. For each day t in the evaluation period:
       a. Select training data from t-440 to t
       b. Fit HAR model on training window
       c. Generate forecast for t+h using features at time t
       d. Store forecast and actual value
       e. Slide window one day forward
    
    Parameters
    ----------
    data : pd.DataFrame
        Complete dataset with features and target, indexed by date
    window_size : int
        Size of rolling training window (default: 441)
    feature_cols : List[str], optional
        List of feature column names. If None, uses ['RV_lag1', 'RV_weekly', 'RV_monthly']
    target_col : str
        Name of target column (default: 'target')
    min_train_size : int
        Minimum training size required (default: 441)
        
    Returns
    -------
    pd.DataFrame
        DataFrame with columns: date, actual, forecast
    """
    if feature_cols is None:
        feature_cols = ['RV_lag1', 'RV_weekly', 'RV_monthly']
    
    # Validate data
    required_cols = feature_cols + [target_col]
    missing_cols = set(required_cols) - set(data.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Ensure data is sorted by date
    data = data.sort_index()
    
    # Initialize results storage
    results = []
    
    # Total number of samples
    n_samples = len(data)
    
    # Start forecasting after we have enough data for the first window
    start_idx = window_size
    
    print(f"Starting rolling window forecast with window_size={window_size}")
    print(f"Total samples: {n_samples}, Starting from index: {start_idx}")
    
    # Rolling window loop
    for t in range(start_idx, n_samples):
        # Define training window: from t-window_size to t (inclusive of t)
        train_start = t - window_size
        train_end = t + 1  # +1 because Python slicing is exclusive at the end
        
        # Get training data
        train_data = data.iloc[train_start:train_end]
        
        # Prepare training features and target
        X_train = train_data[feature_cols].values
        y_train = train_data[target_col].values
        
        # Fit HAR model
        model = HARModel()
        model.fit(X_train, y_train)
        
        # Get features at time t for forecasting
        X_forecast = data.iloc[t:t+1][feature_cols].values
        
        # Generate forecast
        y_forecast = model.predict(X_forecast)[0]
        
        # Get actual value
        y_actual = data.iloc[t][target_col]
        
        # Store result
        results.append({
            'date': data.index[t],
            'actual': y_actual,
            'forecast': y_forecast
        })
        
        # Progress update
        if (t - start_idx + 1) % 100 == 0:
            print(f"Processed {t - start_idx + 1} forecasts...")
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results)
    results_df = results_df.set_index('date')
    
    print(f"Completed {len(results_df)} rolling window forecasts")
    
    return results_df


def forecast_for_period(
    data: pd.DataFrame,
    start_date: str,
    end_date: str,
    window_size: int = 441,
    feature_cols: List[str] = None,
    target_col: str = 'target'
) -> pd.DataFrame:
    """
    Generate forecasts for a specific time period.
    
    Parameters
    ----------
    data : pd.DataFrame
        Complete dataset with features and target
    start_date : str
        Start date for evaluation period (YYYY-MM-DD)
    end_date : str
        End date for evaluation period (YYYY-MM-DD)
    window_size : int
        Size of rolling training window (default: 441)
    feature_cols : List[str], optional
        List of feature column names
    target_col : str
        Name of target column
        
    Returns
    -------
    pd.DataFrame
        Forecasts for the specified period
    """
    # Convert dates to datetime
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
    
    # Filter data to include training window before start_date
    # We need at least window_size days before start_date
    earliest_required = start_date - pd.Timedelta(days=window_size + 50)  # Add buffer for weekends
    
    # Filter data
    data_filtered = data[data.index >= earliest_required].copy()
    
    print(f"\nForecasting for period: {start_date.date()} to {end_date.date()}")
    print(f"Using data from {data_filtered.index[0].date()} to {data_filtered.index[-1].date()}")
    
    # Perform rolling window forecast
    forecasts = rolling_window_forecast(
        data=data_filtered,
        window_size=window_size,
        feature_cols=feature_cols,
        target_col=target_col
    )
    
    # Filter forecasts to the evaluation period
    forecasts_period = forecasts[(forecasts.index >= start_date) & (forecasts.index <= end_date)]
    
    print(f"Generated {len(forecasts_period)} forecasts for evaluation period")
    
    return forecasts_period
