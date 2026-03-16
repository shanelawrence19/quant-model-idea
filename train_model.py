"""
Main script to train and backtest the trading model
"""
import sys
import logging
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from config import TradingConfig
from data import DataManager
from features import FeatureEngineer
from models import ModelTrainer
from backtest import BacktestEngine
from utils import setup_logging, print_section


def main():
    """Main training pipeline"""
    
    # Setup logging
    setup_logging(logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Configuration - EASILY CHANGEABLE
    config = TradingConfig(
        symbol="AAPL",  # Change this to any stock symbol
        model_type="stacking",  # Options: xgboost, lightgbm, ridge, random_forest, stacking, voting
        start_date="2022-08-18",  # Use daily data - wider available
        end_date=None,  # None = today
    )
    
    print_section(f"Training Model for {config.symbol}")
    
    # Step 1: Fetch and prepare data
    print_section("Step 1: Data Collection & Preparation")
    data_manager = DataManager(config)
    data_manager.fetch_data(force_refresh=False)
    df = data_manager.prepare_3h_data()
    df = data_manager.remove_outliers(df)
    logger.info(f"Data shape: {df.shape}")
    logger.info(f"Date range: {df['date'].min()} to {df['date'].max()}")
    
    # Step 2: Feature engineering
    print_section("Step 2: Feature Engineering")
    feature_engineer = FeatureEngineer(config)
    df = feature_engineer.engineer_features(df)
    feature_cols = feature_engineer.get_feature_columns(df)
    logger.info(f"Generated {len(feature_cols)} features")
    logger.info(f"Features: {feature_cols[:10]}...")  # Show first 10
    
    # Step 3: Prepare training data
    print_section("Step 3: Data Preparation for Training")
    
    # Remove target and metadata from features
    X = df[feature_cols].values
    y = df['target'].values
    
    # Split by time
    train_df, test_df = data_manager.train_test_split(df, test_size=config.test_size)
    
    # Get indices for train and test
    train_size = len(train_df)
    X_train = X[:train_size]
    y_train = y[:train_size]
    X_test = X[train_size:]
    y_test = y[train_size:]
    
    # Further split train into train and validation
    val_split = int(len(X_train) * (1 - config.validation_size / (1 - config.test_size)))
    X_train_split = X_train[:val_split]
    y_train_split = y_train[:val_split]
    X_val = X_train[val_split:]
    y_val = y_train[val_split:]
    
    logger.info(f"Train set size: {len(X_train_split)}")
    logger.info(f"Validation set size: {len(X_val)}")
    logger.info(f"Test set size: {len(X_test)}")
    
    # Step 4: Train model
    print_section("Step 4: Model Training")
    trainer = ModelTrainer(config)
    metrics = trainer.train(X_train_split, y_train_split, X_val, y_val)
    trainer.save()
    
    # Step 5: Evaluate on test set
    print_section("Step 5: Test Set Evaluation")
    test_pred = trainer.predict(X_test)
    test_accuracy = (test_pred > 0.5).astype(int)
    test_accuracy = (test_accuracy == y_test).mean()
    logger.info(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Step 6: Backtest
    print_section("Step 6: Backtesting")
    backtester = BacktestEngine(config)
    
    # Get predictions for the entire test set
    test_pred_probs = trainer.predict(X_test)
    
    # Align test data with predictions
    test_returns_df = test_df.iloc[len(test_df) - len(X_test):].reset_index(drop=True)
    
    backtest_results = backtester.run_backtest(test_returns_df, test_pred_probs, prediction_threshold=0.5)
    backtester.print_summary(backtest_results)
    
    # Feature importance
    print_section("Feature Importance")
    importance = trainer.get_feature_importance()
    if importance:
        sorted_features = sorted(
            [(feature_cols[i], importance[i]) for i in importance],
            key=lambda x: x[1],
            reverse=True
        )
        for feat_name, importance_val in sorted_features[:10]:
            logger.info(f"{feat_name}: {importance_val:.4f}")
    
    print_section("Training Complete")
    logger.info(f"Model saved to: {config.get_model_path()}")
    logger.info(f"Ready for live prediction!")


if __name__ == "__main__":
    main()
