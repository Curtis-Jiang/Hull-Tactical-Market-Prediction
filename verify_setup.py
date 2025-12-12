
from utils import create_synthetic_data, load_data
from features import preprocess_data
import pandas as pd

def test_pipeline():
    print("Testing pipeline...")
    # 1. Test Data Generation
    df = create_synthetic_data(200)
    print(f"Generated synthetic data shape: {df.shape}")
    
    # 2. Test Feature Engineering
    df_feat = preprocess_data(df)
    print(f"Processed data shape: {df_feat.shape}")
    print("Columns:", df_feat.columns.tolist())
    
    # 3. Check for expected columns
    expected = ['lag_1', 'rolling_mean_5', 'rsi']
    missing = [c for c in expected if c not in df_feat.columns]
    
    if missing:
        print(f"FAILED: Missing columns {missing}")
    else:
        print("SUCCESS: Pipeline verification complete.")

if __name__ == "__main__":
    test_pipeline()
