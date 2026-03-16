"""Backtesting engine for trading strategies"""
import pandas as pd
import numpy as np
import logging
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


class BacktestEngine:
    """Simple backtesting engine"""
    
    def __init__(self, config):
        self.config = config
        self.trades = []
        self.returns = []
    
    def run_backtest(
        self,
        df: pd.DataFrame,
        predictions: np.ndarray,
        prediction_threshold: float = 0.5
    ) -> Dict:
        """
        Run backtest on historical data
        
        Args:
            df: DataFrame with OHLCV data
            predictions: Model predictions (probabilities)
            prediction_threshold: Threshold for taking trades
            
        Returns:
            Dictionary with backtest results
        """
        self.trades = []
        
        capital = self.config.initial_capital
        position = None  # None = no position, 'LONG' or 'SHORT'
        entry_price = 0
        entry_index = 0
        
        equity_curve = [capital]
        positions = []
        
        # Ensure predictions align with df
        valid_start = len(df) - len(predictions)
        
        for i in range(valid_start, len(df) - 1):
            pred_idx = i - valid_start
            current_price = df.iloc[i]['close']
            
            # Exit conditions for existing positions
            if position == 'LONG':
                profit_pct = (current_price - entry_price) / entry_price
                
                # Check stop loss or take profit
                if profit_pct <= -self.config.stop_loss_pct:
                    # Stop loss hit
                    exit_price = entry_price * (1 - self.config.stop_loss_pct)
                    self._record_trade(entry_index, i, entry_price, exit_price, 'LONG')
                    capital = capital * (1 + profit_pct - self.config.commission)
                    position = None
                    
                elif profit_pct >= self.config.take_profit_pct:
                    # Take profit hit
                    exit_price = entry_price * (1 + self.config.take_profit_pct)
                    self._record_trade(entry_index, i, entry_price, exit_price, 'LONG')
                    capital = capital * (1 + profit_pct - self.config.commission)
                    position = None
            
            # Entry conditions
            if position is None and pred_idx < len(predictions):
                pred = predictions[pred_idx]
                
                if pred > prediction_threshold:
                    # Go long
                    position = 'LONG'
                    entry_price = current_price * (1 + self.config.slippage)
                    entry_index = i
            
            # Record equity
            equity_curve.append(capital)
            positions.append(position)
        
        # Close any open position at the end
        if position == 'LONG':
            exit_price = df.iloc[-1]['close']
            profit_pct = (exit_price - entry_price) / entry_price
            self._record_trade(entry_index, len(df) - 1, entry_price, exit_price, 'LONG')
            capital = capital * (1 + profit_pct - self.config.commission)
        
        # Calculate metrics
        returns = pd.Series(equity_curve).pct_change().dropna()
        
        metrics = {
            'total_return': (equity_curve[-1] - self.config.initial_capital) / self.config.initial_capital,
            'final_capital': equity_curve[-1],
            'number_of_trades': len(self.trades),
            'winning_trades': sum(1 for trade in self.trades if trade['profit'] > 0),
            'losing_trades': sum(1 for trade in self.trades if trade['profit'] <= 0),
            'average_return_per_trade': np.mean([trade['profit_pct'] for trade in self.trades]) if self.trades else 0,
            'sharpe_ratio': self._calculate_sharpe_ratio(returns),
            'max_drawdown': self._calculate_max_drawdown(equity_curve),
            'win_rate': sum(1 for trade in self.trades if trade['profit'] > 0) / len(self.trades) if self.trades else 0,
            'equity_curve': equity_curve,
            'positions': positions
        }
        
        return metrics
    
    def _record_trade(self, entry_idx: int, exit_idx: int, entry_price: float, 
                     exit_price: float, direction: str):
        """Record a completed trade"""
        profit = (exit_price - entry_price) if direction == 'LONG' else (entry_price - exit_price)
        profit_pct = (profit / entry_price)
        
        self.trades.append({
            'entry_idx': entry_idx,
            'exit_idx': exit_idx,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'direction': direction,
            'profit': profit,
            'profit_pct': profit_pct
        })
    
    @staticmethod
    def _calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
        """Calculate Sharpe ratio"""
        if len(returns) < 2:
            return 0
        
        excess_returns = returns - risk_free_rate / 252  # Assuming ~252 trading periods
        return excess_returns.mean() / excess_returns.std() * np.sqrt(252)
    
    @staticmethod
    def _calculate_max_drawdown(equity_curve: list) -> float:
        """Calculate maximum drawdown"""
        if len(equity_curve) < 2:
            return 0
        
        cum_max = np.maximum.accumulate(equity_curve)
        drawdown = (np.array(equity_curve) - cum_max) / cum_max
        return np.min(drawdown)
    
    def print_summary(self, metrics: Dict):
        """Print backtest summary"""
        logger.info("\n" + "="*50)
        logger.info("BACKTEST RESULTS")
        logger.info("="*50)
        logger.info(f"Total Return: {metrics['total_return']*100:.2f}%")
        logger.info(f"Final Capital: ${metrics['final_capital']:,.2f}")
        logger.info(f"Number of Trades: {metrics['number_of_trades']}")
        logger.info(f"Winning Trades: {metrics['winning_trades']}")
        logger.info(f"Losing Trades: {metrics['losing_trades']}")
        logger.info(f"Win Rate: {metrics['win_rate']*100:.2f}%")
        logger.info(f"Average Return per Trade: {metrics['average_return_per_trade']*100:.2f}%")
        logger.info(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        logger.info(f"Max Drawdown: {metrics['max_drawdown']*100:.2f}%")
        logger.info("="*50 + "\n")
