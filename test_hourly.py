#!/usr/bin/env python3
"""Test hourly data loading"""

import sys
sys.path.insert(0, '/home/shane/quant-model/src')

from config import TradingConfig
from data import DataManager

def test_hourly():
    """Test hourly data loading"""
    print("Testing hourly data loading...\n")
    
    config = TradingConfig(symbol="AAPL", model_type="xgboost")
    
    print("Configuration:")
    print(f"   Symbol: {config.symbol}")
    print(f"   Interval: {config.interval}")
    print(f"   Start Date: {config.start_date}\n")
    
    print("Fetching hourly data...")
    data_manager = DataManager(config)
    df = data_manager.fetch_data(force_refresh=True)
    
    print(f"   Loaded {len(df)} hourly candles\n")
    
    print("Data info:")
    print("   First 5 rows:")
    print(df.head())
    print("\n   Last 5 rows:")
    print(df.tail())
    
    print("\nStatistics:")
    print(f"   Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"   Price range: ${df['close'].min():.2f} to ${df['close'].max():.2f}")
    print(f"   Avg volume: {df['volume'].mean():,.0f}")
    
    print("\nHourly data test passed!")
    print(f"   With {len(df)} hourly candles, we have {len(df)/6.5:.1f} trading days of data (6.5 hours/day)")
    return True

if __name__ == "__main__":
    try:
        success = test_hourly()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\nTest failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
