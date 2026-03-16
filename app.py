"""
Streamlit GUI for the Quantitative Trading Model
Run with: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys
from pathlib import Path
import logging

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from config import TradingConfig
from data import DataManager
from features import FeatureEngineer
from models import ModelTrainer, EnsembleTrainer
from backtest import BacktestEngine

# Configure logging
logging.basicConfig(level=logging.WARNING)

# Page configuration
st.set_page_config(
    page_title="Trading Model",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .positive {
        color: #09ab3b;
    }
    .negative {
        color: #d62728;
    }
    </style>
""", unsafe_allow_html=True)

def load_model_and_data(symbol: str, model_type: str = "xgboost", start_date: str = None):
    """Load trained ensemble model and prepare data"""
    config = TradingConfig(symbol=symbol, model_type=model_type, start_date=start_date or "2024-09-01")
    
    try:
        # Check if ensemble model exists (check for xgboost component)
        model_dir = config.get_model_path().parent
        ensemble_xgb_path = model_dir / "ensemble_xgboost.pkl"
        
        if not ensemble_xgb_path.exists():
            return None, None, None, f"Ensemble model not found for {symbol}. Please train first."
        
        # Load data
        data_manager = DataManager(config)
        data_manager.fetch_data(force_refresh=False)
        df = data_manager.prepare_3h_data()
        df = data_manager.remove_outliers(df)
        
        # Engineer features
        feature_engineer = FeatureEngineer(config)
        df = feature_engineer.engineer_features(df)
        
        # Load ensemble model
        trainer = EnsembleTrainer(config)
        trainer.load()
        
        return df, trainer, config, None
        
    except Exception as e:
        return None, None, None, str(e)


def get_signal_for_stock(symbol: str, model_type: str = "xgboost", start_date: str = None):
    """Get prediction signal for a single stock"""
    try:
        df, trainer, config, error = load_model_and_data(symbol, model_type, start_date)
        
        if error:
            return None, error
        
        if df is None or len(df) == 0:
            return None, f"No data for {symbol}"
        
        feature_engineer = FeatureEngineer(config)
        feature_cols = feature_engineer.get_feature_columns(df)
        
        if len(df) < len(feature_cols):
            return None, f"Insufficient data for {symbol}"
        
        # Make prediction
        latest_features = df.iloc[-1][feature_cols].values.reshape(1, -1)
        prediction = trainer.predict_single(latest_features)
        latest_price = df.iloc[-1]['close']
        
        # Determine signal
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
        
        confidence = abs(prediction - 0.5) * 2
        
        return {
            'symbol': symbol,
            'price': latest_price,
            'signal': signal,
            'probability': prediction,
            'confidence': confidence,
            'df': df,
            'trainer': trainer,
            'config': config
        }, None
        
    except Exception as e:
        return None, str(e)


def generate_portfolio_predictions(symbols: list, model_type: str = "xgboost", start_date: str = None):
    """Generate predictions for multiple stocks"""
    results = []
    
    for symbol in symbols:
        signal_data, error = get_signal_for_stock(symbol.strip().upper(), model_type, start_date)
        if error:
            results.append({
                'Symbol': symbol.strip().upper(),
                'Price': 0.0,
                'Signal': 'Error',
                'Probability': 0.0,
                'Confidence': 0.0,
                'Status': 'Error',
                'Error': error,
                'df': None
            })
        else:
            results.append({
                'Symbol': signal_data['symbol'],
                'Price': signal_data['price'],
                'Signal': signal_data['signal'],
                'Probability': signal_data['probability'],
                'Confidence': signal_data['confidence'],
                'Status': 'Success',
                'df': signal_data['df']
            })
    
    return pd.DataFrame(results)


def plot_price_chart(df: pd.DataFrame):
    """Plot interactive price chart"""
    fig = go.Figure()
    
    fig.add_trace(go.Candlestick(
        x=df['date'],
        open=df['open'],
        high=df['high'],
        low=df['low'],
        close=df['close'],
        name='Price'
    ))
    
    fig.update_layout(
        title="Price History",
        yaxis_title="Stock Price (USD)",
        xaxis_rangeslider_visible=False,
        hovermode='x unified',
        height=500
    )
    
    return fig


def plot_returns_distribution(df: pd.DataFrame):
    """Plot returns distribution"""
    returns = df['returns'].dropna() * 100
    
    fig = px.histogram(
        x=returns,
        nbins=50,
        labels={'x': 'Daily Returns (%)', 'y': 'Frequency'},
        title="Distribution of Daily Returns"
    )
    
    # Add mean line
    fig.add_vline(
        x=returns.mean(),
        line_dash="dash",
        line_color="red",
        annotation_text=f"Mean: {returns.mean():.2f}%"
    )
    
    fig.update_layout(height=400, showlegend=False)
    
    return fig


def plot_backtest_results(results: dict):
    """Plot backtest equity curve"""
    equity_curve = results['equity_curve']
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        y=equity_curve,
        mode='lines',
        fill='tozeroy',
        name='Equity',
        line=dict(color='#1f77b4', width=2)
    ))
    
    # Add buy/sell markers
    positions = results.get('positions', [])
    
    # Find positions where trades happen
    trade_indices = []
    for i in range(1, len(positions)):
        if positions[i] != positions[i-1]:
            trade_indices.append(i)
    
    if trade_indices:
        trade_values = [equity_curve[i] for i in trade_indices]
        fig.add_trace(go.Scatter(
            x=trade_indices,
            y=trade_values,
            mode='markers',
            name='Trades',
            marker=dict(size=8, color='red')
        ))
    
    fig.update_layout(
        title="Backtest Results - Equity Curve",
        yaxis_title="Capital ($)",
        xaxis_title="Days",
        hovermode='x unified',
        height=500
    )
    
    return fig


def plot_feature_importance(trainer: EnsembleTrainer, feature_cols: list):
    """Plot feature importance"""
    importance = trainer.get_feature_importance()
    
    if not importance:
        return None
    
    # Get top 15 features, filtering out invalid indices
    sorted_features = sorted(
        [(feature_cols[i], importance[i]) for i in importance if i < len(feature_cols)],
        key=lambda x: x[1],
        reverse=True
    )[:15]
    
    if not sorted_features:
        return None
    
    names = [f[0] for f in sorted_features]
    values = [f[1] for f in sorted_features]
    
    fig = px.bar(
        x=values,
        y=names,
        orientation='h',
        labels={'x': 'Importance', 'y': 'Feature'},
        title="Top 15 Feature Importance"
    )
    
    fig.update_layout(height=400)
    
    return fig


def main():
    st.title("Quantitative Trading Model")
    st.markdown("Train and predict stock movements with machine learning")
    
    # Initialize session state
    if 'training' not in st.session_state:
        st.session_state.training = False
    if 'view_mode' not in st.session_state:
        st.session_state.view_mode = "predict"
    
    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        
        # Stock selection
        symbol = st.text_input(
            "Stock Symbol",
            value="AAPL",
            help="Enter any stock ticker (AAPL, TSLA, MSFT, etc.)"
        ).upper()
        
        # Model type is fixed to ensemble (not user-selectable anymore)
        model_type = "xgboost"  # This is just a placeholder; we use all 3 models in ensemble
        
        st.info("Using ensemble of 3 models: XGBoost, LightGBM, and Random Forest for robust predictions.")
        
        # Date range
        st.subheader("Data Settings")
        start_date = st.text_input(
            "Start Date (YYYY-MM-DD)",
            value="2026-01-14",
            help="Historical data start date. Uses hourly data (1-hour candles). Must be within last 730 days."
        )
        
        st.info("Tip: Using hourly data for realistic quant trading. Keep start date within 730 days of today.")
        
        # Actions
        st.subheader("Actions")
        col1, col2 = st.columns(2)
        
        train_button = col1.button("Train Model", use_container_width=True)
        predict_button = col2.button("Get Prediction", use_container_width=True)
        
        # Portfolio section
        st.divider()
        st.subheader("Portfolio Analysis")
        
        portfolio_input = st.text_input(
            "Stock Symbols (comma-separated)",
            value="AAPL, TSLA, MSFT",
            help="Enter multiple tickers: AAPL, TSLA, MSFT, etc."
        )
        
        portfolio_button = st.button("Analyze Portfolio", use_container_width=True)
        
        st.divider()
    
    # Main content
    if train_button:
        st.session_state.training = True
    
    if st.session_state.get('training', False):
        with st.spinner(f"Training model for {symbol}..."):
            config = TradingConfig(symbol=symbol, model_type=model_type, start_date=start_date)
            
            try:
                # Data preparation
                st.info("Fetching data...")
                data_manager = DataManager(config)
                data_manager.fetch_data(force_refresh=False)
                df = data_manager.prepare_3h_data()
                
                if df is None or len(df) == 0:
                    st.error("No data returned. Try a different stock or date range.")
                    st.session_state.training = False
                    return
                
                st.info(f"Loaded {len(df)} candles")
                df = data_manager.remove_outliers(df)
                st.info(f"After outlier removal: {len(df)} candles")
                
                if len(df) < 30:
                    st.error("❌ Not enough data after cleaning. Need at least 30 days. Try a longer date range or different stock.")
                    st.session_state.training = False
                    return
                
                # Feature engineering
                st.info("Engineering features...")
                feature_engineer = FeatureEngineer(config)
                df = feature_engineer.engineer_features(df)
                feature_cols = feature_engineer.get_feature_columns(df)
                st.info(f"Generated {len(feature_cols)} features, {len(df)} samples remain")
                
                # Train-test split
                X = df[feature_cols].values
                y = df['target'].values
                
                if len(X) < 50:
                    st.error(f"Not enough data for training/testing. Have {len(X)} samples, need at least 50.")
                    st.session_state.training = False
                    return
                
                train_df, test_df = data_manager.train_test_split(df, test_size=0.2)
                train_size = len(train_df)
                
                if train_size < 30:
                    st.error(f"Not enough training data ({train_size} samples). Need ≥30 samples. Try longer date range.")
                    st.session_state.training = False
                    return
                
                X_train = X[:train_size]
                y_train = y[:train_size]
                X_test = X[train_size:]
                y_test = y[train_size:]
                
                if len(X_test) < 5:
                    st.error(f"Not enough test data ({len(X_test)} samples). Need ≥5 samples. Try longer date range.")
                    st.session_state.training = False
                    return
                
                val_split = int(len(X_train) * 0.9)
                X_train_split = X_train[:val_split]
                y_train_split = y_train[:val_split]
                X_val = X_train[val_split:]
                y_val = y_train[val_split:]
                
                st.info(f"Train: {len(X_train_split)}, Val: {len(X_val)}, Test: {len(X_test)}")
                
                # Train model
                st.info("Training ensemble (XGBoost + LightGBM + Random Forest)...")
                trainer = EnsembleTrainer(config)
                metrics = trainer.train(X_train_split, y_train_split, X_val, y_val)
                trainer.save()
                
                # Backtest
                st.info("Backtesting...")
                backtester = BacktestEngine(config)
                test_pred_probs = trainer.predict(X_test)
                test_returns_df = test_df.iloc[len(test_df) - len(X_test):].reset_index(drop=True)
                
                if len(test_pred_probs) != len(test_returns_df):
                    st.warning(f"Prediction size ({len(test_pred_probs)}) != data size ({len(test_returns_df)})")
                
                backtest_results = backtester.run_backtest(test_returns_df, test_pred_probs, prediction_threshold=0.5)
                
                # Results
                st.success("Training completed!")
                
                # Display metrics
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric(
                        "Total Return",
                        f"{backtest_results['total_return']*100:.2f}%",
                        delta=f"{backtest_results['average_return_per_trade']*100:.2f}% avg/trade"
                    )
                
                with col2:
                    st.metric(
                        "Win Rate",
                        f"{backtest_results['win_rate']*100:.1f}%",
                        delta=f"{backtest_results['winning_trades']} wins"
                    )
                
                with col3:
                    st.metric(
                        "Sharpe Ratio",
                        f"{backtest_results['sharpe_ratio']:.2f}",
                        delta="Risk-adjusted returns"
                    )
                
                with col4:
                    st.metric(
                        "Max Drawdown",
                        f"{backtest_results['max_drawdown']*100:.2f}%",
                        delta="Worst peak-to-trough"
                    )
                
                # Charts
                st.subheader("Backtest Analysis")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    try:
                        backtest_chart = plot_backtest_results(backtest_results)
                        if backtest_chart:
                            st.plotly_chart(backtest_chart, use_container_width=True)
                    except Exception as e:
                        st.warning(f"Could not plot backtest chart: {e}")
                
                with col2:
                    try:
                        importance_chart = plot_feature_importance(trainer, feature_cols)
                        if importance_chart:
                            st.plotly_chart(importance_chart, use_container_width=True)
                        else:
                            st.info("Feature importance not available for this model type")
                    except Exception as e:
                        st.warning(f"Could not plot feature importance: {e}")
                
                # Save for later
                st.session_state.last_model = {
                    'symbol': symbol,
                    'model_type': model_type,
                    'df': df,
                    'trainer': trainer,
                    'config': config
                }
                st.session_state.training = False
                
            except Exception as e:
                st.error(f"Error during training: {e}")
                st.session_state.training = False
    
    elif predict_button:
        with st.spinner(f"Loading model and making prediction for {symbol}..."):
            df, trainer, config, error = load_model_and_data(symbol, model_type)
            
            if error:
                st.error(f"{error}")
            elif df is None or len(df) == 0:
                st.error(f"No data available for {symbol}. Try a different stock or check the date range.")
            else:
                try:
                    feature_engineer = FeatureEngineer(config)
                    feature_cols = feature_engineer.get_feature_columns(df)
                    
                    if len(df) < len(feature_cols):
                        st.error(f"Not enough data ({len(df)} rows) for features ({len(feature_cols)}). Try a longer date range.")
                        return
                    
                    # Make prediction
                    latest_features = df.iloc[-1][feature_cols].values.reshape(1, -1)
                    prediction = trainer.predict_single(latest_features)
                    
                    # Determine signal
                    if prediction > 0.55:
                        signal = "STRONG BUY"
                        signal_color = "green"
                    elif prediction > 0.50:
                        signal = "BUY"
                        signal_color = "green"
                    elif prediction < 0.45:
                        signal = "STRONG SELL"
                        signal_color = "red"
                    elif prediction < 0.50:
                        signal = "SELL"
                        signal_color = "red"
                    else:
                        signal = "NEUTRAL"
                        signal_color = "gray"
                    
                    # Display prediction
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Latest Close", f"${df.iloc[-1]['close']:.2f}")
                    
                    with col2:
                        st.metric(
                            "Prediction Probability",
                            f"{prediction:.1%}",
                            delta=f"Signal: {signal}"
                        )
                    
                    with col3:
                        confidence = abs(prediction - 0.5) * 2
                        st.metric("Confidence", f"{confidence:.1%}")
                    
                    st.markdown(f"### {signal}")
                    
                    # Price chart
                    st.subheader("Price History")
                    st.plotly_chart(plot_price_chart(df.tail(252)), use_container_width=True)
                    
                    # Returns distribution
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.plotly_chart(plot_returns_distribution(df), use_container_width=True)
                    
                    with col2:
                        # Simple statistics
                        st.subheader("Statistics")
                        st.metric("52-Week High", f"${df['high'].tail(252).max():.2f}")
                        st.metric("52-Week Low", f"${df['low'].tail(252).min():.2f}")
                        st.metric("Avg Daily Return", f"{df['returns'].mean()*100:.3f}%")
                        st.metric("Daily Volatility", f"{df['returns'].std()*100:.3f}%")
                
                except Exception as e:
                    st.error(f"Error during prediction: {e}")
                    import traceback
                    st.error(traceback.format_exc())
    
    elif portfolio_button:
        if not portfolio_input.strip():
            st.error("❌ Please enter at least one stock symbol")
        else:
            # Parse portfolio symbols
            symbols = [s.strip().upper() for s in portfolio_input.split(",") if s.strip()]
            
            if not symbols:
                st.error("Invalid symbols provided")
            else:
                with st.spinner(f"Analyzing portfolio of {len(symbols)} stocks..."):
                    try:
                        # Generate portfolio predictions with sidebar start_date
                        portfolio_df = generate_portfolio_predictions(symbols, model_type, start_date)
                        
                        if portfolio_df is None or len(portfolio_df) == 0:
                            st.error("Could not generate predictions for portfolio")
                        else:
                            # Display portfolio summary
                            st.subheader("Portfolio Analysis")
                            
                            # Summary metrics
                            st.markdown("---")
                            col1, col2, col3, col4 = st.columns(4)
                            
                            with col1:
                                st.metric("Stocks Analyzed", len(portfolio_df))
                            
                            with col2:
                                buy_signals = len(portfolio_df[portfolio_df['Signal'].str.contains('BUY', na=False)])
                                st.metric("Buy Signals", buy_signals)
                            
                            with col3:
                                sell_signals = len(portfolio_df[portfolio_df['Signal'].str.contains('SELL', na=False)])
                                st.metric("Sell Signals", sell_signals)
                            
                            with col4:
                                avg_confidence = portfolio_df['Confidence'].mean()
                                st.metric("Avg Confidence", f"{avg_confidence:.1%}")
                            
                            st.markdown("---")
                            
                            # Portfolio table
                            st.subheader("Predictions Table")
                            
                            # Format for display
                            display_df = portfolio_df.copy()
                            display_df['Price'] = display_df['Price'].apply(lambda x: f"${x:.2f}")
                            display_df['Probability'] = display_df['Probability'].apply(lambda x: f"{x:.1%}")
                            display_df['Confidence'] = display_df['Confidence'].apply(lambda x: f"{x:.1%}")
                            
                            st.dataframe(
                                display_df[['Symbol', 'Price', 'Signal', 'Probability', 'Confidence', 'Status']],
                                use_container_width=True,
                                hide_index=True
                            )
                            
                            # Detailed view selector
                            st.subheader("Detailed Analysis")
                            
                            selected_stock = st.selectbox(
                                "Select a stock to view details:",
                                options=portfolio_df[portfolio_df['Status'] == 'Success']['Symbol'].tolist(),
                                format_func=lambda x: f"{x} - {portfolio_df[portfolio_df['Symbol']==x].iloc[0]['Signal']}"
                            )
                            
                            if selected_stock:
                                # Get the selected stock's data
                                stock_data = portfolio_df[portfolio_df['Symbol'] == selected_stock].iloc[0]
                                
                                if stock_data['Status'] == 'Success':
                                    col1, col2, col3 = st.columns(3)
                                    
                                    with col1:
                                        st.metric("Latest Close", stock_data['Price'])
                                    
                                    with col2:
                                        st.metric(
                                            "Prediction",
                                            f"{stock_data['Probability']:.1%}",
                                            delta=f"Signal: {stock_data['Signal']}"
                                        )
                                    
                                    with col3:
                                        st.metric("Confidence", f"{stock_data['Confidence']:.1%}")
                                    
                                    # Display charts if data available
                                    if 'df' in stock_data and stock_data['df'] is not None:
                                        df_selected = stock_data['df']
                                        
                                        st.markdown("---")
                                        st.subheader(f"{selected_stock} - Price History")
                                        
                                        col1, col2 = st.columns(2)
                                        
                                        with col1:
                                            try:
                                                st.plotly_chart(plot_price_chart(df_selected.tail(252)), use_container_width=True)
                                            except Exception as e:
                                                st.warning(f"Could not plot price chart: {e}")
                                        
                                        with col2:
                                            try:
                                                st.plotly_chart(plot_returns_distribution(df_selected), use_container_width=True)
                                            except Exception as e:
                                                st.warning(f"Could not plot returns: {e}")
                                else:
                    st.error(f"{stock_data.get('Error', 'Unknown error')}")
                    except Exception as e:
                        st.error(f"Error during portfolio analysis: {e}")
                        import traceback
                        st.error(traceback.format_exc())
    
    else:
        # Default dashboard
        st.info("Use the sidebar to select a stock and train or predict")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### Train")
            st.write("Train a model on any stock ticker with historical data")
        
        with col2:
            st.markdown("### Predict")
            st.write("Get buy/sell signals for the next trading day")
        
        with col3:
            st.markdown("### Analyze")
            st.write("View charts, backtest results, and statistics")
        
        # Sample stocks
        st.subheader("Popular Stocks to Try")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        sample_stocks = ["AAPL", "MSFT", "TSLA", "GOOGL", "AMZN"]
        cols = [col1, col2, col3, col4, col5]
        
        for col, stock in zip(cols, sample_stocks):
            with col:
                if st.button(f"{stock}", use_container_width=True):
                    st.session_state.selected_stock = stock


if __name__ == "__main__":
    main()
