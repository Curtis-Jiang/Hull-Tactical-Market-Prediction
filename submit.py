import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from utils import load_data, create_synthetic_data
from features import preprocess_data

def train_full_model(X, y):
    # Train Ridge
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_scaled, y)
    
    # Train LGBM
    train_data = lgb.Dataset(X, label=y)
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'verbose': -1
    }
    lgbm = lgb.train(params, train_data, num_boost_round=150) # Fixed rounds for full train
    
    return ridge, scaler, lgbm

def make_submission():
    # Load Train Data
    print("Loading training data...")
    df_train = load_data('train.csv')
    if df_train is None:
        print("Using synthetic data for training (DEMO mode)...")
        df_train = create_synthetic_data(2000)
    
    # Process Train
    df_train = preprocess_data(df_train)
    
    drop_cols = ['id', 'date', 'date_id', 'forward_returns', 'risk_free_rate', 'market_forward_excess_returns']
    features = [c for c in df_train.columns if c not in drop_cols]
    
    X_train = df_train[features]
    y_train = df_train['forward_returns']
    
    # Train Models
    print("Training models on full data...")
    ridge_model, scaler, lgbm_model = train_full_model(X_train, y_train)
    
    # Load Test Data
    print("Loading test data...")
    # In a real competition, this file would be provided, or we'd loop via API
    # Here we simulate with a 'test.csv' or synthetic if missing
    df_test = load_data('test.csv')
    if df_test is None:
         print("Using synthetic data for testing (DEMO mode)...")
         df_test = create_synthetic_data(500) # Dummy test set
         
    # Process Test
    # IMPORTANT: We need to ensure test data has same feature engineering applied
    # but we can't create lags if we don't have history. 
    # In this specific loop competition, history is usually provided or accumulated.
    # For this script, we assume df_test contains enough history or is a batch file.
    
    df_test_processed = preprocess_data(df_test)
    
    X_test = df_test_processed[features]
    
    # Predict
    pred_ridge = ridge_model.predict(scaler.transform(X_test))
    pred_lgbm = lgbm_model.predict(X_test)
    
    # Ensemble (e.g., Average)
    final_preds = 0.4 * pred_ridge + 0.6 * pred_lgbm
    
    # Create Submission
    id_col = 'id' if 'id' in df_test_processed.columns else 'date_id'
    submission = pd.DataFrame({
        'date_id': df_test_processed[id_col], # Naming it date_id to be safe or just use whatever
        'prediction': final_preds
    })
    
    # Kaggle usually wants 'id,prediction' or 'date_id,prediction'
    # If the column in test.csv is date_id, likely submission needs date_id
    if id_col == 'date_id':
         submission = submission.rename(columns={'date_id': 'date_id'}) # redundant but clear

    
    submission.to_parquet('submission.parquet', index=False)
    print("Submission file saved to 'submission.parquet'")
    print(submission.head())

if __name__ == "__main__":
    make_submission()
