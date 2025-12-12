import pandas as pd
import numpy as np

def load_data(path):
    """
    Load competition data from CSV files.
    """
    try:
        df = pd.read_csv(path)
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {path}")
        return None

def metric_sharpe(y_true, y_pred):
    """
    Modified Sharpe Ratio as per competition evaluation.
    This is a simplified version; the actual metric might involve specific
    winsorization or other adjustments described in the competition rules.
    
    Sharpe = Mean(Returns) / Std(Returns)
    Here we assume y_pred are weights or signals and y_true are forward returns.
    Portfolio Return R_p = y_pred * y_true
    """
    # specific calculation might depend on if y_pred is binary or continuous
    # Assuming y_pred is a continuous signal proportional to position size
    
    portfolio_returns = y_pred * y_true
    
    mean_ret = np.mean(portfolio_returns)
    std_ret = np.std(portfolio_returns)
    
    if std_ret < 1e-9:
        return 0.0
        
    return mean_ret / std_ret

def create_synthetic_data(n_rows=1000):
    """
    Creates a dummy dataset for testing the pipeline when real data is missing.
    """
    dates = pd.date_range(start='2020-01-01', periods=n_rows, freq='B')
    data = {
        'date': dates,
        'id': range(n_rows),
        'close': np.random.lognormal(mean=0, sigma=0.01, size=n_rows).cumsum(),
        'forward_returns': np.random.normal(0, 0.01, size=n_rows)
    }
    return pd.DataFrame(data)
