"""Data collection and preprocessing module"""
import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class DataManager:
    """Manages data collection and preprocessing"""
    
    def __init__(self, config):
        self.config = config
        self.data = None
    
    def fetch_data(self, force_refresh: bool = False) -> pd.DataFrame:
        """
        Fetch stock data from yfinance or load from cache
        
        Args:
            force_refresh: If True, always fetch from yfinance instead of cache
            
        Returns:
            DataFrame with OHLCV data
        """
        cache_path = self.config.get_data_path()
        
        # Try loading from cache first
        if cache_path.exists() and not force_refresh:
            logger.info(f"Loading data from cache: {cache_path}")
            self.data = pd.read_parquet(cache_path)
            return self.data
        
        # Fetch from yfinance
        logger.info(f"Fetching {self.config.symbol} data from yfinance...")
        try:
            self.data = yf.download(
                self.config.symbol,
                start=self.config.start_date,
                end=self.config.end_date,
                interval=self.config.interval,
                progress=False
            )
            
            # Reset index to have date as column
            self.data = self.data.reset_index()
            # Handle multi-level columns if they exist
            if isinstance(self.data.columns, pd.MultiIndex):
                self.data.columns = [col[0] if isinstance(col, tuple) else col for col in self.data.columns]
            self.data.columns = self.data.columns.str.lower()
            
            # Normalize datetime column name to 'date'
            if 'datetime' in self.data.columns:
                self.data.rename(columns={'datetime': 'date'}, inplace=True)
            
            # Save to cache
            self.data.to_parquet(cache_path)
            logger.info(f"Data saved to cache: {cache_path}")
            
            return self.data
            
        except Exception as e:
            logger.error(f"Error fetching data: {e}")
            raise
    
    def prepare_3h_data(self) -> pd.DataFrame:
        """
        Process data for training (hourly data passes through as-is)
        Returns the data as-is from yfinance
        
        Returns:
            DataFrame with price data
        """
        if self.data is None:
            raise ValueError("No data loaded. Call fetch_data() first.")
        
        df = self.data.copy()
        
        # Ensure datetime column is recognized
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
        
        logger.info(f"Data prepared. Shape: {df.shape}")
        return df
    
    def add_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add returns column"""
        df = df.copy()
        df['returns'] = df['close'].pct_change()
        return df
    
    def remove_outliers(self, df: pd.DataFrame, std_threshold: float = 6.0) -> pd.DataFrame:
        """Remove outliers based on returns"""
        df = df.copy()
        if 'returns' not in df.columns:
            df = self.add_returns(df)
        
        mean_return = df['returns'].mean()
        std_return = df['returns'].std()
        
        outlier_mask = np.abs(df['returns'] - mean_return) <= std_threshold * std_return
        
        removed_count = (~outlier_mask).sum()
        logger.info(f"Removed {removed_count} outlier rows")
        
        return df[outlier_mask].reset_index(drop=True)
    
    def train_test_split(
        self, 
        df: pd.DataFrame, 
        test_size: float = 0.2
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into train and test sets (time-based split)
        
        Args:
            df: Input DataFrame
            test_size: Proportion of data for testing
            
        Returns:
            Tuple of (train_df, test_df)
        """
        split_idx = int(len(df) * (1 - test_size))
        train_df = df[:split_idx].reset_index(drop=True)
        test_df = df[split_idx:].reset_index(drop=True)
        
        logger.info(f"Train/Test split: {len(train_df)} train, {len(test_df)} test")
        return train_df, test_df
