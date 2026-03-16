"""
TROUBLESHOOTING GUIDE
=====================

ERROR: "index 13 is out of bounds for axis 0 with size 0"
==========================================================

CAUSE: Data is empty or not enough data for training

WHY THIS HAPPENS:
1. ✗ Trying to train on today (market hasn't closed yet)
   → Solution: Wait until after market close (4 PM ET)

2. ✗ Stock has no recent data (delisted, suspended, or inactive)
   → Solution: Try a different stock (AAPL, MSFT, TSLA, GOOGL)

3. ✗ Insufficient historical data for training
   → Solution: Use start_date: "2022-08-18" or earlier (more data = better training)

4. ✗ Yahoo Finance temporarily unavailable
   → Solution: Refresh the page and try again

5. ✗ Stock symbol is invalid
   → Solution: Check ticker spelling (TSLA not TSL, AAPL not APPLE)


HOW TO FIX
==========

In the GUI sidebar:

1. Check the START DATE
   • Should be at least 1-2 years ago
   • Example: "2022-08-18" works well
   • Too recent dates cause errors

2. Try a different STOCK SYMBOL
   • AAPL (Apple) - most reliable
   • MSFT (Microsoft)
   • TSLA (Tesla)
   • GOOGL (Google)
   • AMZN (Amazon)

3. Don't train TODAY (if market still open)
   • Wait until 4:30 PM ET (after market close)
   • Then refresh the page

4. If error persists:
   • Clear browser cache (Ctrl+Shift+Del)
   • Close and reopen the GUI
   • Try: streamlit run app.py --logger.level=error


ERROR: "Model not found for X"
==============================

CAUSE: Model hasn't been trained yet

FIX: 
1. Click "🚀 Train Model" button first
2. Wait for training to complete
3. Then click "🔮 Get Prediction"


ERROR: "Error during training: ..."
====================================

CAUSE: Something went wrong during training

COMMON FIXES:
• Try a different stock symbol
• Use a longer date range (add 1+ more year)
• Reduce commission/slippage if customizing
• Restart the GUI: streamlit run app.py


DATA REQUIREMENTS
=================

Minimum:
✓ 50 days of historical data
✓ Trading volume data
✓ OHLC prices

Recommended:
✓ 2+ years historical data
✓ Major stock (high volume)
✓ No gaps in data

Best Stocks to Try:
✓ AAPL (Apple)     - Always has data
✓ MSFT (Microsoft) - Very liquid
✓ TSLA (Tesla)     - Popular
✓ GOOGL (Google)   - Stable
✓ AMZN (Amazon)    - Reliable


TIPS FOR SUCCESS
================

1. START WITH AAPL
   • Type "AAPL" in stock symbol
   • It has 3+ years of data
   • Predictions work reliably

2. USE RECOMMENDED DATE RANGE
   • Start: 2022-08-18 (or earlier)
   • End: Default (today)
   • 3+ years is ideal

3. WAIT FOR MARKET CLOSE
   • Training needs complete daily data
   • Best to train after 4:30 PM ET
   • Monday-Friday only

4. BE PATIENT
   • Training takes 1-2 minutes
   • First run is slower (downloads data)
   • Subsequent runs use cached data

5. CHECK BACKTEST RESULTS
   • Sharpe Ratio > 1.5 is good
   • Win Rate > 50% is good
   • Max Drawdown < 10% is good

6. DON'T RISK REAL MONEY YET
   • Paper trade first
   • Validate on multiple stocks
   • Understand the signals


TESTING CHECKLIST
=================

[ ] Successfully launched GUI
[ ] Can select stock from sidebar
[ ] Can change start date
[ ] Can select different model types
[ ] Training completes without errors
[ ] See metrics and charts
[ ] Can get predictions
[ ] See buy/sell signals
[ ] Charts are interactive
[ ] Equity curve shows backtest P&L


IF STILL HAVING ISSUES
======================

1. Verify Python is working:
   python3 --version  # Should be 3.8+

2. Verify dependencies:
   python3 -m pip list | grep streamlit

3. Check logs for more details:
   streamlit run app.py --logger.level=debug

4. Restart GUI:
   1. Press Ctrl+C to stop
   2. streamlit run app.py
   3. Open http://localhost:8501 in browser

5. Questions?
   • Check README.md for full docs
   • See GUI_GUIDE.md for feature details
   • Review examples.py for code samples
