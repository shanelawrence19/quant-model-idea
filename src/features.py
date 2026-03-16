"""Feature engineering module"""
import pandas as pd
import numpy as np
import ta
import logging

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Generate features for model training"""
    
    def __init__(self, config):
        self.config = config
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer all features for the model
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            DataFrame with engineered features
        """
        df = df.copy()
        
        # Price-based features
        df = self._add_price_features(df)
        
        # Technical indicators
        df = self._add_technical_indicators(df)
        
        # Volatile features
        df = self._add_volatility_features(df)
        
        # Target variable (predict direction of next close)
        df = self._add_target(df)
        
        # Drop rows with NaN values (created by indicators)
        initial_rows = len(df)
        df = df.dropna()
        removed = initial_rows - len(df)
        logger.info(f"Removed {removed} rows with NaN values after feature engineering")
        
        return df.reset_index(drop=True)
    
    def _add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add price-based features"""
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        df['high_low_ratio'] = df['high'] / df['low']
        df['close_open_ratio'] = df['close'] / df['open']
        df['volume_ratio'] = df['volume'] / df['volume'].rolling(window=20).mean()
        
        return df
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators using ta library"""
        
        # Moving averages
        df['sma_5'] = ta.trend.sma_indicator(df['close'], window=5)
        df['sma_20'] = ta.trend.sma_indicator(df['close'], window=20)
        df['ema_12'] = ta.trend.ema_indicator(df['close'], window=12)
        df['ema_26'] = ta.trend.ema_indicator(df['close'], window=26)
        
        # Relative Strength Index
        df['rsi_14'] = ta.momentum.rsi(df['close'], window=14)
        
        # MACD
        macd_indicator = ta.trend.MACD(df['close'])
        df['macd'] = macd_indicator.macd()
        df['macd_signal'] = macd_indicator.macd_signal()
        df['macd_diff'] = macd_indicator.macd_diff()
        
        # Bollinger Bands
        bb_indicator = ta.volatility.BollingerBands(df['close'], window=20, window_dev=2)
        df['bb_high'] = bb_indicator.bollinger_hband()
        df['bb_low'] = bb_indicator.bollinger_lband()
        df['bb_mid'] = bb_indicator.bollinger_mavg()
        df['bb_position'] = (df['close'] - df['bb_low']) / (df['bb_high'] - df['bb_low'])
        
        # ATR (Average True Range)
        df['atr'] = ta.volatility.average_true_range(df['high'], df['low'], df['close'], window=14)
        
        # ADX (Average Directional Index)
        df['adx'] = ta.trend.adx(df['high'], df['low'], df['close'], window=14)
        
        return df
    
    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volatility features"""
        
        # Historical volatility (rolling std of returns)
        df['volatility_5'] = df['returns'].rolling(window=5).std()
        df['volatility_20'] = df['returns'].rolling(window=20).std()
        
        # Parkinson volatility
        df['parkinson_vol'] = np.log(df['high'] / df['low']).rolling(window=20).std()
        
        return df
    
    def _add_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add target variable (predict next close direction)"""
        
        # Target: 1 if next close is higher, 0 otherwise
        df['next_close'] = df['close'].shift(-self.config.forecast_horizon)
        df['target'] = (df['next_close'] > df['close']).astype(int)
        
        # Also add continuous target (next return)
        df['target_return'] = (df['next_close'] - df['close']) / df['close']
        
        return df
    
    def get_feature_columns(self, df: pd.DataFrame) -> list:
        """Get list of feature columns (exclude target and metadata)"""
        exclude_cols = {
            'open', 'high', 'low', 'close', 'volume', 'date',
            'next_close', 'target', 'target_return'
        }
        
        return [col for col in df.columns if col not in exclude_cols]
    
    def create_sequences(
        self, 
        df: pd.DataFrame, 
        lookback: int,
        feature_cols: list
    ) -> tuple:
        """
        Create sequences for sequential models (like LSTM)
        
        Args:
            df: DataFrame with features
            lookback: Number of timesteps to look back
            feature_cols: List of feature columns to use
            
        Returns:
            Tuple of (X, y) arrays
        """
        X, y = [], []
        
        for i in range(len(df) - lookback):
            X.append(df[feature_cols].iloc[i:i+lookback].values)
            y.append(df['target'].iloc[i + lookback])
        
        return np.array(X), np.array(y)
