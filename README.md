# Quantitative Trading Model

A Python-based predictive quantitative trading model for any stock symbol. Supports daily candles with automated feature engineering, multiple ML algorithms, realistic backtesting, and a professional web-based GUI.

## Features

- **Web-Based GUI**: Professional Streamlit interface with stock dropdown, interactive charts, predictions, and backtest visualization
- **Generalized Design**: Train on any stock ticker (AAPL, TSLA, MSFT, etc.)
- **Data Collection**: Automated fetching of historical OHLCV data using yfinance
- **Feature Engineering**: 22 technical indicators (Moving Averages, RSI, MACD, Bollinger Bands, ATR, ADX)
- **Multiple Models**: XGBoost, LightGBM, Ridge Regression, Random Forest
- **Backtesting**: Realistic simulation with:
  - Commission and slippage modeling  
  - Stop loss and take profit levels
  - Position sizing
  - Sharpe ratio & max drawdown tracking
- **Easy Configuration**: Change stock symbol and parameters from the web interface

## Quick Start (3 Steps)

### 1. Install Dependencies

```bash
# Install required packages (Linux with --break-system-packages)
python3 -m pip install -r requirements.txt --break-system-packages

# Or create a virtual environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Web GUI

```bash
# Option 1: Run Streamlit directly
streamlit run app.py

# Option 2: Use the launcher script
./run_gui.sh
```

Then open **http://localhost:8501** in your browser

### 3. Start Trading

1. **Select Stock**: Enter stock ticker in the sidebar (AAPL, TSLA, MSFT, etc.)
2. **Train Model**: Click "🚀 Train Model" to train on historical data
3. **Get Prediction**: Click "🔮 Get Prediction" for buy/sell signals
4. **View Results**: See interactive charts, backtest metrics, and statistics

## GUI Features

### Dashboard
- Stock ticker dropdown/search
- Interactive candlestick charts (flexible lookback period)
- Real-time predictions with confidence scores
- Buy/Sell/Neutral signal indicators

### Prediction View
- Latest closing price
- Model prediction probability (0-1)
- Signal strength (Weak/Strong Buy/Sell)
- Confidence percentage
- 52-week high/low statistics

### Backtest Results
- Equity curve visualization
- Trade entry/exit points
- Win rate and number of trades
- Sharpe ratio and max drawdown
- Feature importance rankings

### Analysis Charts
- Price candlestick chart
- Return distribution histogram
- Performance statistics

## Project Structure

```
quant-model/
├── app.py                    # Streamlit GUI (main entry point)
├── run_gui.sh               # GUI launcher script
├── train_model.py           # CLI training script
├── predict.py               # CLI prediction script
├── examples.py              # Usage examples
├── src/                     # Core package
│   ├── config.py            # Configuration settings
│   ├── data.py              # Data fetching and preprocessing
│   ├── features.py          # Feature engineering
│   ├── models.py            # Model training and prediction
│   ├── backtest.py          # Backtesting engine
│   └── utils.py             # Utility functions
├── data/                    # Data cache directory
├── models/                  # Trained models directory
├── requirements.txt         # Python dependencies
└── README.md
```

## Usage

### Using the Web GUI (Recommended)

```bash
streamlit run app.py
```

Then in your browser:
1. Enter a stock ticker (AAPL, TSLA, MSFT, etc.)
2. Select model type (XGBoost, LightGBM, Ridge, Random Forest)
3. Click "🚀 Train Model" or "🔮 Get Prediction"
4. View interactive charts and metrics

### Using Command Line

**Train a model:**
```bash
python3 train_model.py
```

This trains on AAPL by default. Edit line 28-33 to change stock or model type.

**Make a prediction:**
```bash
python3 predict.py
```

Gets the latest prediction for the trained model's stock.

**See code examples:**
```bash
python3 examples.py
```

### Changing Stock Symbols (CLI)

```python
config = TradingConfig(
    symbol="TSLA",              # ← Change this to any ticker
    model_type="xgboost",       # xgboost, lightgbm, ridge, random_forest
    start_date="2022-08-18",    # 2+ years recommended
    end_date=None,              # None = today
)
```

**Supported Symbols:** Any ticker available on Yahoo Finance
- US Stocks: AAPL, MSFT, TSLA, GOOGL, AMZN, etc.
- Commodities: GC=F (gold), CL=F (crude oil)
- Indices: ^GSPC (S&P 500), ^IXIC (Nasdaq)

### Trading Parameters

In `src/config.py`:

```python
# Position sizing
position_size: float = 0.9      # Risk 90% of capital per trade

# Risk management  
stop_loss_pct: float = 0.05     # Exit if down 5%
take_profit_pct: float = 0.10   # Exit if up 10%

# Costs
commission: float = 0.001       # Broker commission (0.1%)
slippage: float = 0.0005        # Market slippage (0.05%)
```

### Model Parameters

Also in `config.py`:

```python
# Data
start_date: str = "2022-08-18"  # Start of historical data
interval: str = "1d"            # Daily candles

# Model training
model_type: str = "xgboost"     # Algorithm to use
test_size: float = 0.2          # 20% of data for testing
validation_size: float = 0.1    # 10% of training for validation
```

## Features Generated

The model automatically engineers 22 features from OHLCV data:

### Price-Based (5 features)
- Returns, log returns
- High/Low and Close/Open ratios
- Volume ratio

### Technical Indicators (17 features)
- **Trends**: SMA-5, SMA-20, EMA-12, EMA-26, MACD, ADX
- **Momentum**: RSI-14
- **Volatility**: Bollinger Bands (high, mid, low, position), ATR
- **Other**: Historical volatility (5d, 20d, Parkinson)

## Usage Examples

### Train Model on a Different Stock

```bash
# Edit train_model.py, line 28
config = TradingConfig(symbol="TSLA")

# Then run
python3 train_model.py
```

### Use Multiple Models

```python
from src.config import TradingConfig
from src.data import DataManager
from src.features import FeatureEngineer
from src.models import ModelTrainer

# Train multiple models
for model_type in ["xgboost", "lightgbm", "ridge"]:
    config = TradingConfig(symbol="AAPL", model_type=model_type)
    
    # ... fetch data, engineer features ...
    
    trainer = ModelTrainer(config)
    trainer.train(X_train, y_train)
    trainer.save()
    print(f"Saved {model_type} model")
```

### Get Prediction for Any Stock

```python
from src.config import TradingConfig
from src.data import DataManager
from src.features import FeatureEngineer
from src.models import ModelTrainer

symbol = "MSFT"  # Change this
config = TradingConfig(symbol=symbol)

# Load and prepare data
data_mgr = DataManager(config)
df = data_mgr.fetch_data()
df = data_mgr.prepare_3h_data()

# Engineer features
feature_eng = FeatureEngineer(config)
df = feature_eng.engineer_features(df)
feature_cols = feature_eng.get_feature_columns(df)

# Load trained model
trainer = ModelTrainer(config)
trainer.load()

# Get latest prediction
latest_features = df.iloc[-1][feature_cols].values
prediction = trainer.predict_single(latest_features)

if prediction > 0.55:
    print("BUY signal")
elif prediction < 0.45:
    print("SELL signal")
else:
    print("NEUTRAL")
```

### Backtest Custom Parameters

```python
from src.backtest import BacktestEngine

# Use different risk parameters
config.stop_loss_pct = 0.03     # 3% stop loss
config.take_profit_pct = 0.15   # 15% take profit
config.position_size = 0.5      # Risk 50% per trade

backtester = BacktestEngine(config)
results = backtester.run_backtest(test_df, predictions)
backtester.print_summary(results)
```

## Backtest Metrics

- **Total Return**: Overall profit/loss percentage
- **Sharpe Ratio**: Risk-adjusted returns
- **Max Drawdown**: Largest peak-to-trough decline
- **Win Rate**: Percentage of profitable trades
- **Trades**: Total trades executed

## Data Source

- **yfinance**: Free historical data from Yahoo Finance
- **Frequency**: Hourly data (aggregated to 3-hour candles)

## Model Performance Notes

- Initial backtest shows Sharpe ratio and returns depending on:
  - Market conditions
  - Model type and hyperparameters
  - Risk management settings
- Retraining regularly is recommended as markets change
- Always validate on out-of-sample data

## Future Enhancements

- [ ] Web UI for single stock predictions
- [ ] Portfolio optimization across multiple stocks
- [ ] Real-time trading integration
- [ ] Deep learning models (LSTM, Transformer)
- [ ] Advanced risk management (Kelly criterion, dynamic sizing)
- [ ] Distribution to multiple timeframes

## Disclaimer

This is educational software. Use at your own risk. Past performance does not guarantee future results. Always validate strategies on current data before deploying real capital.
