"""
Quick example: Using the trading model for any stock
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from config import TradingConfig
from data import DataManager
from features import FeatureEngineer
from models import ModelTrainer
from backtest import BacktestEngine
import logging

logging.basicConfig(level=logging.INFO)


def train_model_for_stock(symbol: str, model_type: str = "xgboost"):
    """Quick training for any stock symbol"""
    
    print(f"\n{'='*60}")
    print(f"  Training model for {symbol}")
    print(f"{'='*60}\n")
    
    # Configure
    config = TradingConfig(
        symbol=symbol,
        model_type=model_type,
        start_date="2022-08-18",
    )
    
    # Data
    print("Loading data...")
    data_manager = DataManager(config)
    data_manager.fetch_data(force_refresh=False)
    df = data_manager.prepare_3h_data()
    df = data_manager.remove_outliers(df)
    
    # Features
    print("Engineering features...")
    feature_engineer = FeatureEngineer(config)
    df = feature_engineer.engineer_features(df)
    feature_cols = feature_engineer.get_feature_columns(df)
    
    # Prepare training data
    print("Preparing data...")
    X = df[feature_cols].values
    y = df['target'].values
    
    train_df, test_df = data_manager.train_test_split(df, test_size=0.2)
    train_size = len(train_df)
    
    X_train = X[:train_size]
    y_train = y[:train_size]
    X_test = X[train_size:]
    y_test = y[train_size:]
    
    val_split = int(len(X_train) * 0.9)
    X_train_split = X_train[:val_split]
    y_train_split = y_train[:val_split]
    X_val = X_train[val_split:]
    y_val = y_train[val_split:]
    
    # Train
    print(f"Training {model_type} model...")
    trainer = ModelTrainer(config)
    metrics = trainer.train(X_train_split, y_train_split, X_val, y_val)
    trainer.save()
    
    # Backtest
    print("Backtesting...")
    backtester = BacktestEngine(config)
    test_pred_probs = trainer.predict(X_test)
    test_returns_df = test_df.iloc[len(test_df) - len(X_test):].reset_index(drop=True)
    
    backtest_results = backtester.run_backtest(test_returns_df, test_pred_probs, prediction_threshold=0.5)
    backtester.print_summary(backtest_results)
    
    return trainer, config


if __name__ == "__main__":
    # Example: Train for different stocks
    # Just change the symbol!
    
    # Train for AAPL
    trainer_aapl, config_aapl = train_model_for_stock("AAPL", "xgboost")
    
    # To train for Tesla, Microsoft, etc., just do:
    # trainer_tsla, config_tsla = train_model_for_stock("TSLA", "xgboost")
    # trainer_msft, config_msft = train_model_for_stock("MSFT", "lightgbm")
