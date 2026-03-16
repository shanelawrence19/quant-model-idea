"""
GUI User Guide - Quick Reference
"""

# ============================================
# LAUNCHING THE GUI
# ============================================

# Option 1: Direct command
streamlit run app.py

# Option 2: Using launcher script
./run_gui.sh

# The app will start at http://localhost:8501


# ============================================
# SIDEBAR CONTROLS
# ============================================

Stock Symbol:
  - Enter any ticker: AAPL, TSLA, MSFT, GOOGL, AMZN, etc.
  - Supports US stocks, indices, and commodities

Model Type:
  - xgboost (default, best performance)
  - lightgbm (fast gradient boosting)
  - ridge (simple linear model)
  - random_forest (ensemble method)

Start Date:
  - More historical data = better model training
  - Format: YYYY-MM-DD
  - Default: 2022-08-18 (~3 years)

Action Buttons:
  - 🚀 Train Model: Train on selected stock
  - 🔮 Get Prediction: Get buy/sell signal for next day
  - 📊 View Dashboard: See analysis charts


# ============================================
# TRAINING A MODEL
# ============================================

1. Enter stock symbol (e.g., "TSLA")
2. Select model type (default: xgboost)
3. Click "🚀 Train Model"
4. Wait 1-2 minutes for training to complete
5. View results:
   - Total Return %
   - Win Rate
   - Sharpe Ratio
   - Max Drawdown
   - Backtest equity curve
   - Feature importance chart


# ============================================
# MAKING PREDICTIONS
# ============================================

1. Enter stock symbol
2. Click "🔮 Get Prediction"
3. App will load latest model (must be trained first)
4. View prediction:
   - Latest close price
   - Prediction probability (0-1)
   - Signal: STRONG BUY / BUY / NEUTRAL / SELL / STRONG SELL
   - Confidence level (%)

Signal Thresholds:
  - Probability > 0.55: Strong Buy
  - Probability > 0.50: Buy
  - Probability < 0.45: Strong Sell
  - Probability < 0.50: Sell
  - Otherwise: Neutral


# ============================================
# CHARTS AND VISUALIZATIONS
# ============================================

Price Chart (Candlestick)
  - Last 252 trading days (~1 year)
  - Interactive: hover for OHLCV data
  - Zoom and pan with mouse

Backtest Equity Curve
  - Shows account value over time
  - Red markers = trade entry/exit points
  - Helps visualize drawdown and recovery

Feature Importance
  - Top 15 most important features
  - Horizontal bar chart
  - Shows which indicators drive predictions

Returns Distribution
  - Histogram of daily returns
  - Mean return line
  - Shows return volatility


# ============================================
# STATISTICS TAB
# ============================================

- 52-Week High: Maximum price in last year
- 52-Week Low: Minimum price in last year
- Avg Daily Return: Average daily return %
- Daily Volatility: Standard deviation of returns


# ============================================
# KEYBOARD SHORTCUTS
# ============================================

Ctrl+C: Stop the Streamlit server
Ctrl+R: Reload the app
F: Fast rerun


# ============================================
# TROUBLESHOOTING
# ============================================

"Model not found for X"
  → Train the model first with "Train Model" button

"Error fetchng data"
  → Check internet connection
  → Verify stock ticker is valid
  → Try different start date

App won't load
  → Ensure Python 3.8+ installed
  → Reinstall: pip install streamlit==1.28.1

Performance is slow
  → Using LightGBM or Ridge for faster training
  → Close other applications


# ============================================
# TIPS & BEST PRACTICES
# ============================================

1. Use 2+ years of data (longer = more training data)
2. XGBoost generally performs best for stocks
3. Check Sharpe ratio (>1.5 is good)
4. Max drawdown should be <10%
5. Test on multiple stocks to find best performers
6. Retrain monthly as markets change
7. Don't risk real money without paper trading first
