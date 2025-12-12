import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import make_scorer

from utils import load_data, create_synthetic_data, metric_sharpe
from features import preprocess_data

def train_ridge(X_train, y_train, X_val, y_val):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)
    
    val_preds = model.predict(X_val_scaled)
    score = metric_sharpe(y_val, val_preds)
    return model, score

def train_lgbm(X_train, y_train, X_val, y_val):
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val)
    
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'verbose': -1
    }
    
    model = lgb.train(
        params,
        train_data,
        valid_sets=[train_data, val_data],
        num_boost_round=1000,
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=0) # suppress output
        ]
    )
    
    val_preds = model.predict(X_val)
    score = metric_sharpe(y_val, val_preds)
    return model, score

def run_training():
    # Load Data
    data_path = 'train.csv'
    df = load_data(data_path)
    if df is None:
        print("Using synthetic data for training...")
        df = create_synthetic_data(2000)
    
    # Preprocess
    print("Feature Engineering...")
    df = preprocess_data(df)
    
    # Prepare X and y
    # Drop non-feature columns
    drop_cols = ['id', 'date', 'date_id', 'forward_returns', 'risk_free_rate', 'market_forward_excess_returns']
    features = [c for c in df.columns if c not in drop_cols]
    
    X = df[features]
    y = df['forward_returns']
    
    print(f"Training on {len(X)} samples with {len(features)} features.")
    
    # Time Series Split
    tscv = TimeSeriesSplit(n_splits=5)
    
    ridge_scores = []
    lgbm_scores = []
    
    for fold, (train_index, val_index) in enumerate(tscv.split(X)):
        X_train, X_val = X.iloc[train_index], X.iloc[val_index]
        y_train, y_val = y.iloc[train_index], y.iloc[val_index]
        
        # Ridge
        _, r_score = train_ridge(X_train, y_train, X_val, y_val)
        ridge_scores.append(r_score)
        
        # LightGBM
        _, l_score = train_lgbm(X_train, y_train, X_val, y_val)
        lgbm_scores.append(l_score)
        
        print(f"Fold {fold+1} - Ridge Sharpe: {r_score:.4f}, LGBM Sharpe: {l_score:.4f}")
        
    print(f"\nAverage Ridge Sharpe: {np.mean(ridge_scores):.4f}")
    print(f"Average LGBM Sharpe: {np.mean(lgbm_scores):.4f}")

if __name__ == "__main__":
    run_training()
