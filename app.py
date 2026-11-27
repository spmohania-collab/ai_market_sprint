import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from google import genai
from pydantic import BaseModel, Field

from scanner import compute_daily_metrics, fetch_intraday_data

DEFAULT_TICKERS = "RELIANCE.NS, TCS.NS, HDFCBANK.NS, ICICIBANK.NS, INFY.NS"
GEMINI_MODELS = ["gemini-4-argon", "gemini-3.5-flash-lite", "gemini-4-hydrogen"]
IST = ZoneInfo("Asia/Kolkata")
SIGNALS_LOG_PATH = Path(__file__).resolve().parent / "desk_signals_log.csv"


class TradeSetup(BaseModel):
    ticker: str = Field(description="NSE ticker symbol, e.g. RELIANCE.NS")
    signal: str = Field(description="Trade direction: LONG, SHORT, or WAIT")
    entry_level: float = Field(description="Trigger or entry price in INR")
    stop_loss: float = Field(description="Invalidation / stop-loss price in INR")
    target: float = Field(description="Target price into close in INR")


class DeskBrief(BaseModel):
    strongest_stock: str = Field(description="Ticker with strongest relative intraday strength")
    weakest_stock: str = Field(description="Ticker with weakest relative intraday performance")
    market_bias: str = Field(description="Concise overall desk bias, e.g. Bullish, Bearish, or Mixed")
    trade_setups: list[TradeSetup] = Field(description="Actionable trade setups for the scanned tickers")


st.set_page_config(
    page_title="NSE Intraday Desk | OR & VWAP Scanner",
    page_icon="📈",
    layout="wide",
)


@st.cache_data(ttl=120, show_spinner=False)
def load_stock_data(tickers: list[str]) -> dict[str, dict]:
    """Fetch 5m intraday data (5d) and compute OR, VWAP, volume ratio, and price position."""
    results: dict[str, dict] = {}
    for ticker in tickers:
        raw_df = fetch_intraday_data(ticker, period="5d", interval="5m")
        if raw_df.empty:
            continue

        enriched_df, daily_df = compute_daily_metrics(raw_df)
        latest_date = daily_df.iloc[-1]["Date"]
        today_df = enriched_df[enriched_df["Date"].astype(str) == latest_date].copy()
        prior_df = enriched_df[enriched_df["Date"].astype(str) != latest_date]

        latest_row = daily_df.iloc[-1]
        latest_price = float(latest_row["Close"])
        or_high = float(latest_row["OR High"]) if pd.notna(latest_row["OR High"]) else None
        or_low = float(latest_row["OR Low"]) if pd.notna(latest_row["OR Low"]) else None
        current_vwap = float(latest_row["VWAP"]) if pd.notna(latest_row["VWAP"]) else None

        today_vol = float(today_df["Volume"].sum())
        latest_time = today_df.index[-1].strftime("%H:%M")
        if not prior_df.empty:
            prior_same_time = prior_df[prior_df["TimeStr"] <= latest_time]
            avg_prior_vol = prior_same_time.groupby("Date")["Volume"].sum().mean()
            volume_ratio = (today_vol / avg_prior_vol) if avg_prior_vol and avg_prior_vol > 0 else 1.0
        else:
            volume_ratio = 1.0

        if or_high is not None and or_low is not None and current_vwap is not None:
            above_orh = latest_price > or_high
            below_orl = latest_price < or_low
            above_vwap = latest_price > current_vwap
            if above_orh and above_vwap:
                position = "Bullish Breakout (Above ORH & VWAP)"
            elif below_orl and not above_vwap:
                position = "Bearish Breakdown (Below ORL & VWAP)"
            elif above_vwap:
                position = "Constructive (Above VWAP, Inside/Below ORH)"
            else:
                position = "Weak (Below VWAP)"
        else:
            position = "N/A"

        results[ticker] = {
            "enriched_df": enriched_df,
            "today_df": today_df,
            "daily_df": daily_df,
            "summary": {
                "Ticker": ticker,
                "Date": latest_date,
                "OR High": round(or_high, 2) if or_high is not None else None,
                "OR Low": round(or_low, 2) if or_low is not None else None,
                "Latest Price": round(latest_price, 2),
                "Current VWAP": round(current_vwap, 2) if current_vwap is not None else None,
                "Volume Ratio": round(volume_ratio, 2),
                "Above ORH & VWAP": bool(
                    or_high is not None
                    and current_vwap is not None
                    and latest_price > or_high
                    and latest_price > current_vwap
                ),
                "Price Position": position,
                "Last Bar (IST)": latest_row["Last Bar (IST)"],
            },
        }
    return results


STRATEGIES: dict[str, dict[str, str]] = {
    "14:30 Breakdown Short": {
        "entry_time": "14:30",
        "direction": "SHORT",
        "condition": "below_orl_vwap",
        "rule": "Short at 14:30 IST if Close < OR Low and Close < VWAP -> Exit at 15:25 IST.",
    },
    "14:30 Contrarian Bounce Long": {
        "entry_time": "14:30",
        "direction": "LONG",
        "condition": "below_orl_vwap",
        "rule": "Buy at 14:30 IST if Close < OR Low and Close < VWAP -> Exit at 15:25 IST.",
    },
    "10:30 Morning Breakout Long": {
        "entry_time": "10:30",
        "direction": "LONG",
        "condition": "above_orh_vwap",
        "rule": "Buy at 10:30 IST if Close > OR High and Close > VWAP -> Exit at 15:25 IST.",
    },
}


@st.cache_data(ttl=300, show_spinner=False)
def load_60d_intraday_data(tickers: list[str]) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Fetch and enrich 60 days of 5m intraday data once for all backtest strategies."""
    data_map: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for ticker in tickers:
        raw_df = fetch_intraday_data(ticker, period="60d", interval="5m")
        if raw_df.empty:
            continue
        data_map[ticker] = compute_daily_metrics(raw_df)
    return data_map


def run_strategy_backtest(
    data_map: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    strategy_name: str,
) -> pd.DataFrame:
    """Evaluate a configured intraday strategy across the 60-day 5m dataset."""
    cfg = STRATEGIES[strategy_name]
    entry_time = cfg["entry_time"]
    direction = cfg["direction"]
    condition = cfg["condition"]
    trades: list[dict] = []

    for ticker, (enriched_df, daily_df) in data_map.items():
        or_by_date = daily_df.set_index("Date")[["OR High", "OR Low"]].to_dict("index")

        for trade_date, day_df in enriched_df.groupby("Date"):
            date_str = str(trade_date)
            or_vals = or_by_date.get(date_str)
            if not or_vals:
                continue

            or_high = or_vals["OR High"]
            or_low = or_vals["OR Low"]
            if pd.isna(or_high) or pd.isna(or_low):
                continue

            entry_bar = day_df[day_df["TimeStr"] == entry_time]
            exit_bar = day_df[day_df["TimeStr"] == "15:25"]
            if entry_bar.empty or exit_bar.empty:
                continue

            entry_price = float(entry_bar.iloc[0]["Close"])
            vwap_at_entry = entry_bar.iloc[0]["VWAP"]
            exit_price = float(exit_bar.iloc[0]["Close"])
            if pd.isna(vwap_at_entry):
                continue

            vwap_val = float(vwap_at_entry)
            triggered = (
                (entry_price < float(or_low) and entry_price < vwap_val)
                if condition == "below_orl_vwap"
                else (entry_price > float(or_high) and entry_price > vwap_val)
            )
            if not triggered:
                continue

            ret_pct = (
                ((entry_price - exit_price) / entry_price) * 100.0
                if direction == "SHORT"
                else ((exit_price - entry_price) / entry_price) * 100.0
            )
            ref_or = float(or_low) if condition == "below_orl_vwap" else float(or_high)
            ref_label = "OR Low" if condition == "below_orl_vwap" else "OR High"

            trades.append(
                {
                    "Date": date_str,
                    "Ticker": ticker,
                    "Direction": direction,
                    ref_label: round(ref_or, 2),
                    f"VWAP @ {entry_time}": round(vwap_val, 2),
                    f"Entry ({entry_time})": round(entry_price, 2),
                    "Exit (15:25)": round(exit_price, 2),
                    "Return %": round(ret_pct, 2),
                    "Outcome": "WIN" if ret_pct > 0 else "LOSS",
                }
            )

    if not trades:
        return pd.DataFrame()
    return pd.DataFrame(trades).sort_values(["Date", "Ticker"], ascending=[False, True]).reset_index(drop=True)


def build_intraday_chart(ticker: str, stock_data: dict, show_all_days: bool) -> go.Figure:
    """Build an interactive Plotly candlestick + VWAP + Opening Range chart."""
    df = stock_data["enriched_df"] if show_all_days else stock_data["today_df"]
    summary = stock_data["summary"]
    or_high = summary["OR High"]
    or_low = summary["OR Low"]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.76, 0.24],
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price (5m)",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["VWAP"],
            mode="lines",
            name="Intraday VWAP",
            line=dict(color="#f59e0b", width=2),
        ),
        row=1,
        col=1,
    )

    if or_high is not None and or_low is not None:
        if not show_all_days:
            fig.add_hrect(
                y0=or_low,
                y1=or_high,
                fillcolor="rgba(99, 102, 241, 0.08)",
                line_width=0,
                row=1,
                col=1,
            )
        fig.add_hline(
            y=or_high,
            line_dash="dash",
            line_color="#22c55e",
            annotation_text=f"OR High ({or_high:.2f})",
            annotation_position="top left",
            row=1,
            col=1,
        )
        fig.add_hline(
            y=or_low,
            line_dash="dash",
            line_color="#ef4444",
            annotation_text=f"OR Low ({or_low:.2f})",
            annotation_position="bottom left",
            row=1,
            col=1,
        )

    vol_colors = [
        "#26a69a" if c >= o else "#ef5350"
        for o, c in zip(df["Open"], df["Close"])
    ]
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["Volume"],
            name="Volume",
            marker_color=vol_colors,
            opacity=0.75,
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        title=f"{ticker} — Intraday Price, VWAP & Opening Range (IST)",
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        height=560,
        margin=dict(l=16, r=16, t=48, b=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Price (INR)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    return fig


def generate_structured_brief(api_key: str, summary_df: pd.DataFrame, primary_model: str) -> tuple[DeskBrief, str]:
    """Call Gemini API with structured JSON output (Pydantic schema) and fallback on 503."""
    client = genai.Client(api_key=api_key)
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
    market_snapshot = summary_df.to_string(index=False)

    system_instruction = (
        "You are a senior institutional equity sales-trader on an Indian NSE cash & derivatives desk. "
        "Analyze intraday price action relative to Opening Range (09:15-09:25 IST), VWAP, and volume ratio. "
        "Return a valid JSON object matching the provided schema."
    )

    prompt = (
        f"Current Time: {now_ist}\n\n"
        f"Intraday NSE Snapshot:\n{market_snapshot}\n\n"
        "Identify the strongest_stock, weakest_stock, overall market_bias, and provide one trade_setup "
        "(ticker, signal as LONG/SHORT/WAIT, entry_level, stop_loss, target) per scanned stock into the 3:30 PM IST close."
    )

    candidates = [primary_model] + [m for m in GEMINI_MODELS if m != primary_model]
    last_exc: Exception | None = None
    for model_name in candidates:
        try:
            interaction = client.interactions.create(
                model=model_name,
                system_instruction=system_instruction,
                input=prompt,
                response_mime_type="application/json",
                response_format=DeskBrief.model_json_schema(),
                store=False,
                timeout=25.0,
            )
            brief = DeskBrief.model_validate_json(interaction.output_text)
            return brief, model_name
        except Exception as exc:
            last_exc = exc
            err_str = str(exc)
            if "503" in err_str or "service_unavailable" in err_str:
                continue
            raise

    assert last_exc is not None
    raise last_exc


def append_signals_to_csv(brief: DeskBrief, model_used: str) -> Path:
    """Append structured Gemini trade setups with an IST timestamp to desk_signals_log.csv."""
    timestamp_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    rows = [
        {
            "timestamp_ist": timestamp_ist,
            "model_used": model_used,
            "strongest_stock": brief.strongest_stock,
            "weakest_stock": brief.weakest_stock,
            "market_bias": brief.market_bias,
            "ticker": setup.ticker,
            "signal": setup.signal,
            "entry_level": setup.entry_level,
            "stop_loss": setup.stop_loss,
            "target": setup.target,
        }
        for setup in brief.trade_setups
    ]
    if not rows:
        rows = [
            {
                "timestamp_ist": timestamp_ist,
                "model_used": model_used,
                "strongest_stock": brief.strongest_stock,
                "weakest_stock": brief.weakest_stock,
                "market_bias": brief.market_bias,
                "ticker": "",
                "signal": "",
                "entry_level": None,
                "stop_loss": None,
                "target": None,
            }
        ]

    log_df = pd.DataFrame(rows)
    write_header = not SIGNALS_LOG_PATH.exists()
    log_df.to_csv(SIGNALS_LOG_PATH, mode="a", header=write_header, index=False)
    return SIGNALS_LOG_PATH


def render_live_desk_tab(stock_map: dict[str, dict], api_key: str, selected_model: str) -> None:
    summary_df = pd.DataFrame([v["summary"] for v in stock_map.values()])

    st.subheader("Today's Intraday Summary (IST)")
    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "OR High": st.column_config.NumberColumn(format="%.2f"),
            "OR Low": st.column_config.NumberColumn(format="%.2f"),
            "Latest Price": st.column_config.NumberColumn(format="%.2f"),
            "Current VWAP": st.column_config.NumberColumn(format="%.2f"),
            "Volume Ratio": st.column_config.NumberColumn(format="%.2fx"),
            "Above ORH & VWAP": st.column_config.CheckboxColumn(),
        },
    )

    st.subheader("Intraday Price, VWAP & Opening Range Chart")
    col1, col2 = st.columns([2, 1])
    with col1:
        selected_ticker = st.selectbox("Select Stock", options=list(stock_map.keys()))
    with col2:
        show_all_days = st.toggle("Show Full 5-Day Intraday", value=False)

    fig = build_intraday_chart(selected_ticker, stock_map[selected_ticker], show_all_days)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Structured AI Trading Desk Brief")
    if st.button("Generate AI Market Brief", type="primary"):
        if not api_key:
            st.warning("Please paste your Gemini API key in the sidebar to generate the AI Market Brief.")
        else:
            with st.spinner(f"Generating structured desk brief with {selected_model}..."):
                try:
                    brief, used_model = generate_structured_brief(api_key, summary_df, selected_model)
                    log_path = append_signals_to_csv(brief, used_model)
                    st.session_state["latest_brief"] = brief
                    st.session_state["latest_brief_model"] = used_model
                    st.success(f"Structured brief generated (`{used_model}`) and logged to `{log_path.name}`.")
                except Exception as exc:
                    st.error(f"Gemini API error: {exc}")

    if "latest_brief" in st.session_state:
        brief: DeskBrief = st.session_state["latest_brief"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Strongest Stock", brief.strongest_stock)
        c2.metric("Weakest Stock", brief.weakest_stock)
        c3.metric("Market Bias", brief.market_bias)

        if brief.trade_setups:
            setups_df = pd.DataFrame([s.model_dump() for s in brief.trade_setups])
            st.dataframe(
                setups_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "ticker": "Ticker",
                    "signal": "Signal",
                    "entry_level": st.column_config.NumberColumn("Entry Level", format="%.2f"),
                    "stop_loss": st.column_config.NumberColumn("Stop Loss", format="%.2f"),
                    "target": st.column_config.NumberColumn("Target", format="%.2f"),
                },
            )

    if SIGNALS_LOG_PATH.exists():
        with st.expander("Signal Log History (desk_signals_log.csv)"):
            log_history_df = pd.read_csv(SIGNALS_LOG_PATH)
            st.dataframe(log_history_df.tail(25), use_container_width=True, hide_index=True)


def summarize_strategy(trades_df: pd.DataFrame) -> tuple[int, float, float, float]:
    """Return (total_trades, win_rate_pct, avg_return_pct, cumulative_return_pct)."""
    if trades_df.empty:
        return 0, 0.0, 0.0, 0.0
    total_trades = len(trades_df)
    win_rate = float((trades_df["Return %"] > 0).mean() * 100.0)
    avg_return = float(trades_df["Return %"].mean())
    cum_return = float(((1.0 + trades_df["Return %"] / 100.0).prod() - 1.0) * 100.0)
    return total_trades, win_rate, avg_return, cum_return


def render_backtest_tab(tickers: list[str]) -> None:
    st.subheader("60-Day Historical Strategy Backtest (5m IST)")

    with st.spinner("Loading 60-day 5m dataset across configured tickers..."):
        data_map = load_60d_intraday_data(tickers)

    if not data_map:
        st.warning("No 60-day intraday data available for the configured tickers.")
        return

    comparison_rows = []
    strategy_trades: dict[str, pd.DataFrame] = {}
    for name in STRATEGIES:
        df = run_strategy_backtest(data_map, name)
        strategy_trades[name] = df
        total_trades, win_rate, avg_return, cum_return = summarize_strategy(df)
        comparison_rows.append(
            {
                "Strategy": name,
                "Total Trades": total_trades,
                "Win Rate %": round(win_rate, 1),
                "Average Return %": round(avg_return, 2),
                "Total Cumulative Return %": round(cum_return, 2),
            }
        )

    st.markdown("#### 60-Day Strategy Comparison")
    st.dataframe(
        pd.DataFrame(comparison_rows),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Win Rate %": st.column_config.NumberColumn(format="%.1f%%"),
            "Average Return %": st.column_config.NumberColumn(format="%+.2f%%"),
            "Total Cumulative Return %": st.column_config.NumberColumn(format="%+.2f%%"),
        },
    )

    selected_strategy = st.selectbox("Strategy Selector", options=list(STRATEGIES.keys()))
    st.caption(STRATEGIES[selected_strategy]["rule"])

    trades_df = strategy_trades[selected_strategy]
    if trades_df.empty:
        st.info(f"No qualifying trades found for '{selected_strategy}' across the last 60 days.")
        return

    total_trades, win_rate, avg_return, cum_return = summarize_strategy(trades_df)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Trades", f"{total_trades}")
    m2.metric("Win Rate %", f"{win_rate:.1f}%")
    m3.metric("Average Return %", f"{avg_return:+.2f}%")
    m4.metric("Total Cumulative Return %", f"{cum_return:+.2f}%")

    st.dataframe(
        trades_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Return %": st.column_config.NumberColumn(format="%+.2f%%"),
        },
    )


def main() -> None:
    st.title("NSE Intraday Desk — Opening Range & VWAP Scanner")
    st.caption(
        "5-minute NSE intraday scanner (Asia/Kolkata IST) with Opening Range (09:15–09:25), "
        "cumulative intraday VWAP, structured Gemini AI trade setups, and 60-day backtesting."
    )

    with st.sidebar:
        st.header("Desk Configuration")
        api_key_input = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="Paste your Gemini API key...",
            help="Used to call Gemini for the structured AI Market Brief.",
        )
        tickers_raw = st.text_area(
            "NSE Stock Tickers (comma-separated)",
            value=DEFAULT_TICKERS,
            height=90,
            help="Use Yahoo Finance NSE symbols ending in .NS",
        )
        if st.button("Refresh Market Data", use_container_width=True):
            st.cache_data.clear()

        st.divider()
        selected_model = st.selectbox("AI Model", options=GEMINI_MODELS, index=0)

    tickers = [t.strip().upper() for t in tickers_raw.split(",") if t.strip()]
    if not tickers:
        st.warning("Please enter at least one NSE ticker in the sidebar.")
        return

    with st.spinner("Fetching 5-minute intraday data (IST)..."):
        stock_map = load_stock_data(tickers)

    if not stock_map:
        st.error("No market data could be loaded for the specified tickers.")
        return

    effective_api_key = api_key_input.strip() or os.environ.get("GEMINI_API_KEY", "").strip()

    tab_live, tab_backtest = st.tabs(["Live Desk & AI Brief", "60-Day Strategy Backtest"])
    with tab_live:
        render_live_desk_tab(stock_map, effective_api_key, selected_model)
    with tab_backtest:
        render_backtest_tab(tickers)


if __name__ == "__main__":
    main()
