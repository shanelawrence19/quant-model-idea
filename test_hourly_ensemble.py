#!/usr/bin/env python3
"""Test ensemble training with hourly data"""

import sys
sys.path.insert(0, '/home/shane/quant-model/src')

from config import TradingConfig
from data import DataManager
from features import FeatureEngineer
from models import EnsembleTrainer

def test_hourly_ensemble():
    """Test ensemble training with hourly data"""
    print("Testing ensemble training with hourly data...\n")
    
    config = TradingConfig(symbol="AAPL", model_type="xgboost")
    
    print("Loading hourly data...")
    data_manager = DataManager(config)
    data_manager.fetch_data(force_refresh=False)
    df = data_manager.prepare_3h_data()
    df = data_manager.remove_outliers(df)
    
    print(f"   Loaded {len(df)} hourly candles\n")
    
    print("Engineering features (with 24-hour lookback)...")
    feature_engineer = FeatureEngineer(config)
    df = feature_engineer.engineer_features(df)
    feature_cols = feature_engineer.get_feature_columns(df)
    
    print(f"   Generated {len(feature_cols)} features")
    print(f"   Remaining samples: {len(df)}\n")
    
    # Train-test split
    X = df[feature_cols].values
    y = df['target'].values
    
    train_size = int(len(df) * 0.8)
    X_train = X[:train_size]
    y_train = y[:train_size]
    X_val = X[train_size:]
    y_val = y[train_size:]
    
    print("Training ensemble with hourly data...")
    print(f"   Train: {len(X_train)}, Val: {len(X_val)}\n")
    
    trainer = EnsembleTrainer(config)
    metrics = trainer.train(X_train, y_train, X_val, y_val)
    
    print("\nTraining metrics:")
    for key, val in metrics.items():
        print(f"   {key}: {val:.4f}")
    
    # Save
    print("\nSaving ensemble...")
    trainer.save()
    print("   Saved\n")
    
    # Make prediction
    print("Making prediction for latest hour...")
    latest_features = df.iloc[-1][feature_cols].values.reshape(1, -1)
    prediction = trainer.predict_single(latest_features)
    
    latest_price = df.iloc[-1]['close']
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
    
    print(f"   Latest price: ${latest_price:.2f}")
    print(f"   Next hour prediction: {prediction:.1%} (UP)")
    print(f"   Signal: {signal}")
    print(f"   Confidence: {confidence:.1%}")
    
    print("\nHourly ensemble training test passed!")
    return True

if __name__ == "__main__":
    try:
        success = test_hourly_ensemble()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\nTest failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
