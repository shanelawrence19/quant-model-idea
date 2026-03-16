"""
Script to make predictions on latest data
"""
import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from config import TradingConfig
from data import DataManager
from features import FeatureEngineer
from models import ModelTrainer
from utils import setup_logging, print_section


def predict_next_move(symbol: str, model_type: str = "xgboost"):
    """
    Make a prediction for the next 3-hour candle
    
    Args:
        symbol: Stock symbol (e.g., 'AAPL')
        model_type: Model type to use
        
    Returns:
        Prediction probability (0-1) and signal
    """
    
    # Setup
    setup_logging(logging.INFO)
    logger = logging.getLogger(__name__)
    
    config = TradingConfig(symbol=symbol, model_type=model_type)
    
    print_section(f"Predicting Next Move for {symbol}")
    
    # Load data
    logger.info("Loading data...")
    data_manager = DataManager(config)
    data_manager.fetch_data(force_refresh=False)
    df = data_manager.prepare_3h_data()
    df = data_manager.remove_outliers(df)
    
    # Engineer features
    logger.info("Engineering features...")
    feature_engineer = FeatureEngineer(config)
    df = feature_engineer.engineer_features(df)
    feature_cols = feature_engineer.get_feature_columns(df)
    
    # Get latest features
    latest_features = df.iloc[-1][feature_cols].values.reshape(1, -1)
    
    # Load model
    logger.info("Loading model...")
    trainer = ModelTrainer(config)
    trainer.feature_columns = feature_cols
    trainer.load()
    
    # Make prediction
    prediction = trainer.predict_single(latest_features)
    
    # Print results
    print_section("Prediction Results")
    logger.info(f"Symbol: {symbol}")
    logger.info(f"Latest Close: ${df.iloc[-1]['close']:.2f}")
    logger.info(f"Prediction Probability: {prediction:.4f}")
    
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
    
    logger.info(f"Signal: {signal}")
    logger.info(f"Confidence: {abs(prediction - 0.5) * 2 * 100:.1f}%")
    
    return prediction, signal


if __name__ == "__main__":
    # Example: predict for AAPL
    predict_next_move("AAPL", model_type="xgboost")
