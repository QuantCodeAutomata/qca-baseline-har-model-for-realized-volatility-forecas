"""
Data Loader Module

This module handles data ingestion from the Massive API for SPX 5-minute intraday prices
and VIX daily closing prices.
"""

import os
from typing import List, Tuple
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from massive import RESTClient


def load_spx_intraday_data(
    ticker: str = "SPX",
    from_date: str = "2014-05-01",
    to_date: str = "2025-05-27",
    timespan: str = "minute",
    multiplier: int = 5,
    api_key: str = None
) -> pd.DataFrame:
    """
    Load SPX 5-minute intraday bar data from Massive API.
    
    Parameters
    ----------
    ticker : str
        Ticker symbol (default: "SPX")
    from_date : str
        Start date in YYYY-MM-DD format
    to_date : str
        End date in YYYY-MM-DD format
    timespan : str
        Timespan for aggregates (default: "minute")
    multiplier : int
        Multiplier for timespan (default: 5 for 5-minute bars)
    api_key : str, optional
        Massive API key. If None, reads from MASSIVE_TOKEN environment variable
        
    Returns
    -------
    pd.DataFrame
        DataFrame with columns: timestamp, open, high, low, close, volume
        Index is datetime
    """
    if api_key is None:
        api_key = os.getenv("MASSIVE_TOKEN")
        if api_key is None:
            raise ValueError("API key must be provided or set in MASSIVE_TOKEN environment variable")
    
    client = RESTClient(api_key=api_key)
    
    print(f"Fetching {ticker} {multiplier}-{timespan} data from {from_date} to {to_date}...")
    
    aggs = []
    try:
        for agg in client.list_aggs(
            ticker=ticker,
            multiplier=multiplier,
            timespan=timespan,
            from_=from_date,
            to=to_date,
            limit=50000
        ):
            aggs.append(agg)
    except Exception as e:
        print(f"Error fetching data: {e}")
        raise
    
    if not aggs:
        raise ValueError(f"No data returned for {ticker} from {from_date} to {to_date}")
    
    # Convert to DataFrame
    df = pd.DataFrame([{
        'timestamp': agg.get('t', agg.get('timestamp')),
        'open': agg.get('o', agg.get('open')),
        'high': agg.get('h', agg.get('high')),
        'low': agg.get('l', agg.get('low')),
        'close': agg.get('c', agg.get('close')),
        'volume': agg.get('v', agg.get('volume', 0))
    } for agg in aggs])
    
    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = df.set_index('timestamp')
    df = df.sort_index()
    
    print(f"Loaded {len(df)} bars from {df.index[0]} to {df.index[-1]}")
    
    return df


def load_vix_daily_data(
    ticker: str = "VIX",
    from_date: str = "2014-05-01",
    to_date: str = "2025-05-27",
    api_key: str = None
) -> pd.DataFrame:
    """
    Load VIX daily closing prices from Massive API.
    
    Parameters
    ----------
    ticker : str
        Ticker symbol (default: "VIX")
    from_date : str
        Start date in YYYY-MM-DD format
    to_date : str
        End date in YYYY-MM-DD format
    api_key : str, optional
        Massive API key. If None, reads from MASSIVE_TOKEN environment variable
        
    Returns
    -------
    pd.DataFrame
        DataFrame with columns: date, close
        Index is date
    """
    if api_key is None:
        api_key = os.getenv("MASSIVE_TOKEN")
        if api_key is None:
            raise ValueError("API key must be provided or set in MASSIVE_TOKEN environment variable")
    
    client = RESTClient(api_key=api_key)
    
    print(f"Fetching {ticker} daily data from {from_date} to {to_date}...")
    
    aggs = []
    try:
        for agg in client.list_aggs(
            ticker=ticker,
            multiplier=1,
            timespan="day",
            from_=from_date,
            to=to_date,
            limit=50000
        ):
            aggs.append(agg)
    except Exception as e:
        print(f"Error fetching VIX data: {e}")
        raise
    
    if not aggs:
        raise ValueError(f"No data returned for {ticker} from {from_date} to {to_date}")
    
    # Convert to DataFrame
    df = pd.DataFrame([{
        'timestamp': agg.get('t', agg.get('timestamp')),
        'close': agg.get('c', agg.get('close'))
    } for agg in aggs])
    
    # Convert timestamp to date
    df['date'] = pd.to_datetime(df['timestamp'], unit='ms').dt.date
    df = df.set_index('date')
    df = df[['close']].sort_index()
    
    print(f"Loaded {len(df)} daily VIX values from {df.index[0]} to {df.index[-1]}")
    
    return df


def filter_trading_hours(
    df: pd.DataFrame,
    start_hour: int = 9,
    start_minute: int = 30,
    end_hour: int = 16,
    end_minute: int = 0
) -> pd.DataFrame:
    """
    Filter intraday data to retain only regular trading hours (09:30-16:00 EST).
    
    Parameters
    ----------
    df : pd.DataFrame
        Intraday data with datetime index
    start_hour : int
        Trading start hour (default: 9)
    start_minute : int
        Trading start minute (default: 30)
    end_hour : int
        Trading end hour (default: 16)
    end_minute : int
        Trading end minute (default: 0)
        
    Returns
    -------
    pd.DataFrame
        Filtered DataFrame with only trading hours
    """
    df = df.copy()
    
    # Extract time components
    time = df.index.time
    start_time = pd.Timestamp(f"1900-01-01 {start_hour:02d}:{start_minute:02d}:00").time()
    end_time = pd.Timestamp(f"1900-01-01 {end_hour:02d}:{end_minute:02d}:00").time()
    
    # Filter for trading hours (09:30 to 16:00, exclusive of 16:00)
    mask = (time >= start_time) & (time < end_time)
    df_filtered = df[mask]
    
    print(f"Filtered to trading hours: {len(df_filtered)} bars remaining")
    
    return df_filtered


def align_data_to_trading_days(
    intraday_df: pd.DataFrame,
    daily_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Align VIX daily data to days where SPX intraday data is available.
    
    Parameters
    ----------
    intraday_df : pd.DataFrame
        SPX intraday data with datetime index
    daily_df : pd.DataFrame
        VIX daily data with date index
        
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        Aligned intraday and daily DataFrames
    """
    # Get unique trading dates from intraday data
    trading_dates = pd.Series(intraday_df.index.date).unique()
    trading_dates = pd.DatetimeIndex(trading_dates).date
    
    # Filter daily data to only include trading dates
    daily_df_aligned = daily_df[daily_df.index.isin(trading_dates)]
    
    print(f"Aligned to {len(daily_df_aligned)} trading days")
    
    return intraday_df, daily_df_aligned
