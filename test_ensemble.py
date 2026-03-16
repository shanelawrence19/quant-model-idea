#!/usr/bin/env python3
"""Test ensemble trainer"""

import sys
sys.path.insert(0, '/home/shane/quant-model/src')

from config import TradingConfig
from data import DataManager
from features import FeatureEngineer
from models import EnsembleTrainer
import numpy as np

def test_ensemble():
    """Test ensemble training and prediction"""
    print("Testing EnsembleTrainer...\n")
    
    # Setup
    config = TradingConfig(symbol="AAPL", model_type="xgboost")
    print("Loading AAPL data...")
    
    # Load data
    data_manager = DataManager(config)
    data_manager.fetch_data(force_refresh=False)
    df = data_manager.prepare_3h_data()
    df = data_manager.remove_outliers(df)
    print(f"   Loaded {len(df)} days\n")
    
    # Engineer features
    print("Engineering features...")
    feature_engineer = FeatureEngineer(config)
    df = feature_engineer.engineer_features(df)
    feature_cols = feature_engineer.get_feature_columns(df)
    print(f"   Generated {len(feature_cols)} features\n")
    
    # Prepare training data
    X = df[feature_cols].values
    y = df['target'].values
    
    train_size = int(len(df) * 0.8)
    X_train = X[:train_size]
    y_train = y[:train_size]
    X_val = X[train_size:]
    y_val = y[train_size:]
    
    print("Training ensemble (3 models)...")
    print(f"   Train: {len(X_train)}, Val: {len(X_val)}\n")
    
    # Train ensemble
    trainer = EnsembleTrainer(config)
    metrics = trainer.train(X_train, y_train, X_val, y_val)
    
    print("\nTraining metrics:")
    for key, val in metrics.items():
        print(f"   {key}: {val:.4f}")
    
    # Save models
    print("\nSaving ensemble...")
    trainer.save()
    print("   Saved\n")
    
    # Load and predict
    print("Loading ensemble and making prediction...")
    trainer2 = EnsembleTrainer(config)
    trainer2.load()
    print("   Loaded\n")
    
    # Make prediction on latest data
    latest_features = df.iloc[-1][feature_cols].values.reshape(1, -1)
    prediction = trainer2.predict_single(latest_features)
    
    print("Ensemble prediction for latest day:")
    print(f"   Price: ${df.iloc[-1]['close']:.2f}")
    print(f"   Prediction: {prediction:.1%} (UP)")
    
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
    print(f"   Confidence: {confidence:.1%}\n")
    
    # Test feature importance
    print("Feature importance (ensemble average):")
    importance = trainer2.get_feature_importance()
    if importance:
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]
        for idx, imp in sorted_features:
            if idx < len(feature_cols):
                print(f"   {feature_cols[idx]}: {imp:.4f}")
    
    print("\nEnsemble test passed!")
    return True

if __name__ == "__main__":
    try:
        success = test_ensemble()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\nTest failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
