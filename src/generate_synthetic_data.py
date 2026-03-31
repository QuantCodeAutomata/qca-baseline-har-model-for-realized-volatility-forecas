"""
Synthetic Data Generator

This module generates synthetic SPX intraday and VIX daily data for testing purposes
when the Massive API is not available.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_synthetic_spx_intraday(
    start_date: str = "2014-05-01",
    end_date: str = "2025-05-27",
    initial_price: float = 1900.0,
    volatility: float = 0.015
) -> pd.DataFrame:
    """
    Generate synthetic SPX 5-minute intraday data.
    
    Parameters
    ----------
    start_date : str
        Start date
    end_date : str
        End date
    initial_price : float
        Initial SPX price
    volatility : float
        Daily volatility
        
    Returns
    -------
    pd.DataFrame
        Synthetic intraday data
    """
    print(f"Generating synthetic SPX data from {start_date} to {end_date}...")
    
    # Generate trading days (weekdays only)
    date_range = pd.bdate_range(start=start_date, end=end_date)
    
    all_data = []
    current_price = initial_price
    
    for date in date_range:
        # Generate 78 5-minute bars for each day (09:30-16:00)
        times = pd.date_range(
            start=f"{date.date()} 09:30:00",
            periods=78,
            freq='5min'
        )
        
        # Generate intraday returns with realistic volatility
        intraday_vol = volatility / np.sqrt(252 * 78)  # Scale to 5-minute
        returns = np.random.normal(0, intraday_vol, 78)
        
        # Generate prices
        prices = current_price * np.exp(np.cumsum(returns))
        
        # Create bars
        for i, (time, price) in enumerate(zip(times, prices)):
            all_data.append({
                'timestamp': time,
                'open': price * (1 + np.random.uniform(-0.0001, 0.0001)),
                'high': price * (1 + np.random.uniform(0, 0.0005)),
                'low': price * (1 - np.random.uniform(0, 0.0005)),
                'close': price,
                'volume': np.random.randint(1000000, 5000000)
            })
        
        # Update current price for next day
        current_price = prices[-1]
    
    df = pd.DataFrame(all_data)
    df = df.set_index('timestamp')
    
    print(f"Generated {len(df)} intraday bars across {len(date_range)} trading days")
    
    return df


def generate_synthetic_vix_daily(
    start_date: str = "2014-05-01",
    end_date: str = "2025-05-27",
    base_vix: float = 15.0
) -> pd.DataFrame:
    """
    Generate synthetic VIX daily data.
    
    Parameters
    ----------
    start_date : str
        Start date
    end_date : str
        End date
    base_vix : float
        Base VIX level
        
    Returns
    -------
    pd.DataFrame
        Synthetic VIX data
    """
    print(f"Generating synthetic VIX data from {start_date} to {end_date}...")
    
    # Generate trading days
    date_range = pd.bdate_range(start=start_date, end=end_date)
    
    # Generate VIX values with mean reversion
    vix_values = []
    current_vix = base_vix
    
    for date in date_range:
        # Mean reversion with volatility
        shock = np.random.normal(0, 2.0)
        mean_reversion = 0.1 * (base_vix - current_vix)
        current_vix = max(10.0, current_vix + mean_reversion + shock)
        
        vix_values.append({
            'date': date.date(),
            'close': current_vix
        })
    
    df = pd.DataFrame(vix_values)
    df = df.set_index('date')
    
    print(f"Generated {len(df)} daily VIX values")
    
    return df


if __name__ == "__main__":
    # Test generation
    spx_data = generate_synthetic_spx_intraday()
    vix_data = generate_synthetic_vix_daily()
    
    print("\nSPX Data Sample:")
    print(spx_data.head())
    print("\nVIX Data Sample:")
    print(vix_data.head())
