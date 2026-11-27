# NSE Intraday Desk — Opening Range & VWAP Scanner

An interactive NSE intraday market scanner, AI trading desk brief generator, and 60-day strategy backtester built with **Python**, **Streamlit**, **Plotly**, **yfinance**, and the **Google GenAI SDK (`google-genai`)**.

## Architecture

```text
ai_market_sprint/
├── scanner.py             # Core IST (Asia/Kolkata) 5m data fetcher, Opening Range & VWAP engine
├── app.py                 # Streamlit dashboard: Live Desk, Structured AI Brief, 60-Day Backtest
├── desk_signals_log.csv   # Auto-generated CSV log of structured Gemini AI trade setups (IST)
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

- **`scanner.py`** fetches 5-minute intraday OHLCV data via `yfinance`, normalizes timestamps to `Asia/Kolkata` (IST), computes daily Opening Range High/Low from the first three 5-minute candles (`09:15`, `09:20`, `09:25` IST), and calculates cumulative intraday VWAP reset per trading day.
- **`app.py`** imports `fetch_intraday_data` and `compute_daily_metrics` from `scanner.py` so the CLI scanner, live dashboard, and 60-day backtester share one calculation source of truth.

## Features

1. **Live Intraday Scanner (IST)**
   - Configurable NSE ticker list in the sidebar (default: `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `ICICIBANK.NS`, `INFY.NS`).
   - Summary table with Opening Range High/Low, Latest Price, Current VWAP, Volume Ratio (vs. prior days at the same IST time), and Price Position.
   - Interactive Plotly 5-minute candlestick + Volume chart with intraday VWAP and shaded Opening Range bands.

2. **Structured AI Trading Desk Brief & CSV Signal Logger**
   - Uses `google-genai` (`client.interactions.create`) with `response_mime_type="application/json"` and a Pydantic schema (`DeskBrief` + `TradeSetup`).
   - Renders `strongest_stock`, `weakest_stock`, and `market_bias` metric cards alongside structured trade setups (`ticker`, `signal`, `entry_level`, `stop_loss`, `target`).
   - Appends every run with an IST timestamp to `desk_signals_log.csv`.

3. **60-Day Historical Strategy Backtest**
   - Compares three intraday strategies across the last 60 days of 5-minute data for all configured tickers:
     - **14:30 Breakdown Short**: Short at `14:30` IST if `Close < OR Low` and `Close < VWAP` → Exit at `15:25` IST.
     - **14:30 Contrarian Bounce Long**: Buy at `14:30` IST if `Close < OR Low` and `Close < VWAP` → Exit at `15:25` IST.
     - **10:30 Morning Breakout Long**: Buy at `10:30` IST if `Close > OR High` and `Close > VWAP` → Exit at `15:25` IST.
   - Displays a side-by-side comparison table plus per-strategy Win Rate %, Average Return %, Total Cumulative Return %, and full trade log.

## Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the CLI Scanner
```bash
python scanner.py
```

### 3. Launch the Interactive Dashboard
```bash
python -m streamlit run app.py
```
Open `http://localhost:8501` in your browser, paste your Gemini API key (or set `GEMINI_API_KEY` in your environment), and explore the live desk and backtest tabs.
