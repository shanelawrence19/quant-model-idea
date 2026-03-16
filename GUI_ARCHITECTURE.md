"""
GUI Overview and Architecture
"""

STREAMLIT GUI FEATURES
======================

┌─────────────────────────────────────────────────────────────┐
│                    TRADING MODEL GUI                        │
│                   📈 Web Interface                           │
└─────────────────────────────────────────────────────────────┘

┌──────────────────────┐  ┌───────────────────────────────────┐
│     SIDEBAR          │  │      MAIN CONTENT                 │
├──────────────────────┤  ├───────────────────────────────────┤
│                      │  │                                   │
│ Configuration        │  │  Dashboard / Predictions / Results│
│ ├─ Stock Symbol  📝  │  │                                   │
│ ├─ Model Type    📊  │  │  ┌─────────────────────────────┐  │
│ ├─ Start Date    📅  │  │  │   Price Candlestick Chart   │  │
│                      │  │  │  (Interactive, Zoomable)    │  │
│ Actions              │  │  └─────────────────────────────┘  │
│ ├─ 🚀 Train Model    │  │                                   │
│ ├─ 🔮 Get Prediction │  │  ┌─────────────────────────────┐  │
│ └─ 📊 Dashboard      │  │  │  Prediction Results         │  │
│                      │  │  │  ├─ Latest Close: $XXX.XX   │  │
│                      │  │  │  ├─ Probability: XX%        │  │
│                      │  │  │  ├─ Signal: BUY/SELL        │  │
│                      │  │  │  └─ Confidence: XX%         │  │
│                      │  │  └─────────────────────────────┘  │
│                      │  │                                   │
└──────────────────────┘  └───────────────────────────────────┘


WORKFLOW
========

START
  │
  ├─→ Select Stock Symbol (AAPL)
  │
  ├─→ Choose Model (XGBoost)
  │
  ├─→ Click "🚀 Train Model"
  │    ├─ Fetch historical data
  │    ├─ Engineer 22 features
  │    ├─ Train ML model
  │    ├─ Run backtest
  │    └─ Save model
  │
  ├─→ View Results
  │    ├─ Performance metrics
  │    ├─ Backtest equity curve
  │    ├─ Feature importance
  │    └─ Trade statistics
  │
  ├─→ Click "🔮 Get Prediction"
  │    ├─ Load trained model
  │    ├─ Fetch latest data
  │    ├─ Engineer features
  │    ├─ Generate prediction
  │    └─ Display trading signal
  │
  └─→ GET SIGNAL (BUY/SELL)


KEY COMPONENTS
==============

1. SIDEBAR
   - Stock selection: Any Yahoo Finance ticker
   - Model selection: 4 algorithms to choose from
   - Date range: Customize training data period
   - Action buttons: Train, Predict, Dashboard

2. MAIN DISPLAY (TABS)
   
   Dashboard View:
   - Welcome screen
   - Quick start guides
   - Sample stocks to try (AAPL, MSFT, TSLA, etc.)
   
   Training View:
   - Progress indicators
   - Real-time status messages
   - Results metrics
   - Performance charts
   
   Prediction View:
   - Current price
   - Prediction strength
   - Trading signal (colors indicate buy/sell)
   - Confidence percentage
   - Price history chart
   - Statistics

3. INTERACTIVE CHARTS
   - Candlestick chart: Click to zoom, hover for OHLCV
   - Equity curve: See profit/loss over backtest period
   - Feature importance: Top 15 indicators
   - Returns distribution: Histogram of daily returns

4. METRICS DISPLAY
   - Total Return: % profit on backtest
   - Win Rate: % of profitable trades
   - Sharpe Ratio: Risk-adjusted returns
   - Max Drawdown: Worst peak-to-trough decline
   - Number of Trades: Total executed
   - Avg Return per Trade: Average profit/trade


SIGNALS EXPLAINED
=================

🟢 STRONG BUY (Probability > 0.55)
   └─ Confidence in up direction is strong
   └─ Aggressive traders: Consider entry

🟢 BUY (Probability > 0.50)
   └─ Model predicts price increase
   └─ Conservative signal, good risk/reward

⚪ NEUTRAL (0.45 < Probability < 0.50)
   └─ Model is unsure
   └─ Wait for stronger signal

🔴 SELL (Probability < 0.50)
   └─ Model predicts price decrease
   └─ Consider exit or short position

🔴 STRONG SELL (Probability < 0.45)
   └─ Confidence in down direction is strong
   └─ Urgent exit recommended


TECHNICAL ARCHITECTURE
======================

Frontend:  Streamlit (Web UI)
  ├─ Interactive widgets
  ├─ Sidebar navigation
  ├─ Dynamic content updates
  └─ Real-time charts

Backend:   Python modules
  ├─ config.py       → Configuration management
  ├─ data.py         → Data fetching & prep
  ├─ features.py     → Feature engineering
  ├─ models.py       → ML training/prediction
  └─ backtest.py     → Performance simulation

Data Flow:
  
  Stock Ticker
      ↓
  yfinance (fetch data)
      ↓
  DataManager (prepare)
      ↓
  FeatureEngineer (22 features)
      ↓
  ModelTrainer (train/predict)
      ↓
  BacktestEngine (simulate trades)
      ↓
  Streamlit (display results)


PERFORMANCE OPTIMIZATION
==========================

- Model caching: Trained models saved to disk
- Data caching: Downloads cached for 24 hours
- Feature caching: Reuse computation when possible
- Streamlit @st.cache: Cache expensive operations


SUPPORTED STOCKS
================

US Stocks:     AAPL, MSFT, TSLA, GOOGL, AMZN, etc.
Commodities:   GC=F (Gold), CL=F (Crude Oil)
Cryptocurrencies: BTC-USD, ETH-USD (requires data)
Indices:       ^GSPC (S&P 500), ^IXIC (Nasdaq)


FILES INCLUDED
==============

✅ app.py              - Main Streamlit GUI (15KB)
✅ run_gui.sh          - Launcher script
✅ train_model.py      - CLI training
✅ predict.py          - CLI prediction
✅ examples.py         - Code examples
✅ GUI_GUIDE.md        - User manual (this file)
✅ README.md           - Full documentation
✅ requirements.txt    - All dependencies

✅ src/
   ├─ config.py        - Settings & parameters
   ├─ data.py          - Data pipeline
   ├─ features.py      - Feature engineering
   ├─ models.py        - ML algorithms
   ├─ backtest.py      - Simulation engine
   └─ utils.py         - Helper functions

✅ data/               - Cached data files
✅ models/             - Trained model files
