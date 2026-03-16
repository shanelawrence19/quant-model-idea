"""Configuration module for trading model"""
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

@dataclass
class TradingConfig:
    """Configuration for trading model"""
    
    # Stock symbol(s) to trade
    symbol: str = "AAPL"
    
    # Data collection
    interval: str = "1h"  # 1h for hourly (more realistic for quant trading)
    start_date: str = "2026-01-14"  # Last ~6 weeks of hourly data (within 730-day yfinance limit)
    end_date: Optional[str] = None
    
    # Feature engineering
    lookback_window: int = 24  # 24 hourly candles = 1 day of trading
    forecast_horizon: int = 1  # Predict 1 candle ahead (1 hour)
    
    # Model training
    model_type: str = "xgboost"  # options: xgboost, lightgbm, lstm, ridge
    test_size: float = 0.2
    validation_size: float = 0.1
    random_state: int = 42
    
    # Backtesting
    initial_capital: float = 100000
    commission: float = 0.001  # 0.1% commission
    slippage: float = 0.0005  # 0.05% slippage
    position_size: float = 0.9  # Use 90% of capital per trade
    stop_loss_pct: float = 0.05  # 5% stop loss
    take_profit_pct: float = 0.10  # 10% take profit
    
    # Paths
    data_dir: Path = Path("data")
    model_dir: Path = Path("models")
    
    def __post_init__(self):
        """Create directories if they don't exist"""
        self.data_dir.mkdir(exist_ok=True)
        self.model_dir.mkdir(exist_ok=True)
    
    def get_data_path(self) -> Path:
        """Get path for storing data"""
        return self.data_dir / f"{self.symbol}_{self.interval}.parquet"
    
    def get_model_path(self) -> Path:
        """Get path for storing model"""
        return self.model_dir / f"{self.symbol}_{self.model_type}.pkl"


# Default config
DEFAULT_CONFIG = TradingConfig()
