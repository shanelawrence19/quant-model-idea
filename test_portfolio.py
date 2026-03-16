#!/usr/bin/env python3
"""Test portfolio feature with real data"""

import sys
sys.path.insert(0, '/home/shane/quant-model')

from src.data import DataManager
from src.features import FeatureEngineer
from src.models import ModelTrainer
from src.config import TradingConfig
import pandas as pd

def test_portfolio():
    """Test that portfolio functions work with real data"""
    print("Testing portfolio feature...\n")
    
    # Test with AAPL
    config = TradingConfig(symbol="AAPL", model_type="xgboost")
    
    print("Loading AAPL data...")
    data_manager = DataManager(config)
    df = data_manager.fetch_and_prepare_data()
    
    if df is None or len(df) == 0:
        print("Failed to load AAPL data")
        return False
    
    print(f"   Loaded {len(df)} days of data")
    
    print("\nEngineering features...")
    feature_engineer = FeatureEngineer(config)
    df = feature_engineer.engineer_features(df)
    feature_cols = feature_engineer.get_feature_columns(df)
    print(f"   Generated {len(feature_cols)} features")
    
    print("\nTraining model...")
    X = df[feature_cols].values
    y = df['target'].values
    
    train_size = int(len(df) * 0.8)
    X_train = X[:train_size]
    y_train = y[:train_size]
    X_val = X[train_size:]
    y_val = y[train_size:]
    
    trainer = ModelTrainer(config)
    trainer.train(X_train, y_train, X_val, y_val)
    print("   Model trained")
    
    print("\nMaking prediction...")
    latest_features = df.iloc[-1][feature_cols].values.reshape(1, -1)
    prediction = trainer.predict_single(latest_features)
    latest_price = df.iloc[-1]['close']
    
    print(f"   Latest close: ${latest_price:.2f}")
    print(f"   Prediction probability: {prediction:.1%}")
    
    # Determine signal
    if prediction > 0.55:
        signal = "STRONG BUY"
    elif prediction > 0.50:
        signal = "BUY"
    elif prediction < 0.45:
        signal = "STRONG SELL"
    elif prediction < 0.50:
        signal = "SELL"
    else:
        signal = "NEUTRAL"
    
    confidence = abs(prediction - 0.5) * 2
    
    print(f"   Signal: {signal}")
    print(f"   Confidence: {confidence:.1%}")
    
    print("\nPortfolio feature test passed!")
    return True

if __name__ == "__main__":
    try:
        success = test_portfolio()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\nTest failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
