import pandas as pd
import numpy as np

def create_lag_features(df, target_col, lags=[1, 2, 3, 5, 10, 21]):
    """
    Creates lag features for the specified target column.
    """
    for lag in lags:
        df[f'lag_{lag}'] = df[target_col].shift(lag)
    return df

def create_rolling_features(df, target_col, windows=[5, 21, 60]):
    """
    Creates rolling mean and std features.
    """
    for window in windows:
        df[f'rolling_mean_{window}'] = df[target_col].rolling(window=window).mean()
        df[f'rolling_std_{window}'] = df[target_col].rolling(window=window).std()
    return df

def create_bi_features(df, high='high', low='low', close='close'):
     ## if we have OHLC data
    if all(col in df.columns for col in [high, low, close]):
         df['rsi'] = calculate_rsi(df[close])
    return df

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def preprocess_data(df):
    """
    Master function to apply all feature engineering.
    ASSUMES: df is sorted by date because it's time series.
    """
    df = df.copy()
    
    # Ensure sorted by date if 'date' column exists
    if 'date' in df.columns:
        df = df.sort_values('date')
    
    # We might need to base features on a 'price' or 'return' column
    # For now, let's assume 'close' exists for feature generation
    if 'close' in df.columns:
        df = create_lag_features(df, 'close')
        df = create_rolling_features(df, 'close')
        df = create_bi_features(df)
        
    return df.dropna()
