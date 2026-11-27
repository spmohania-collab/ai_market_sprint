import pandas as pd
import yfinance as yf


TICKERS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"]
OR_TIMES = {"09:15", "09:20", "09:25"}


def fetch_intraday_data(ticker: str, period: str = "5d", interval: str = "5m") -> pd.DataFrame:
    """Fetch intraday OHLCV data and convert index timestamps to Asia/Kolkata (IST)."""
    df = yf.Ticker(ticker).history(period=period, interval=interval)
    if df.empty:
        return df

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata")
    else:
        df.index = df.index.tz_convert("Asia/Kolkata")

    return df


def compute_daily_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute intraday VWAP for every bar and Opening Range High/Low for each trading day."""
    df = df.copy()
    df["Date"] = df.index.date
    df["TimeStr"] = df.index.strftime("%H:%M")

    # Intraday VWAP reset per trading day using Typical Price
    df["TypicalPrice"] = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["PV"] = df["TypicalPrice"] * df["Volume"]
    df["CumPV"] = df.groupby("Date")["PV"].cumsum()
    df["CumVol"] = df.groupby("Date")["Volume"].cumsum()
    df["VWAP"] = df["CumPV"] / df["CumVol"].replace(0, pd.NA)

    daily_rows = []
    for trade_date, day_df in df.groupby("Date"):
        or_df = day_df[day_df["TimeStr"].isin(OR_TIMES)]
        or_high = or_df["High"].max() if not or_df.empty else float("nan")
        or_low = or_df["Low"].min() if not or_df.empty else float("nan")
        latest_bar = day_df.iloc[-1]

        daily_rows.append(
            {
                "Date": str(trade_date),
                "OR High": or_high,
                "OR Low": or_low,
                "Close": float(latest_bar["Close"]),
                "VWAP": float(latest_bar["VWAP"]) if pd.notna(latest_bar["VWAP"]) else float("nan"),
                "Last Bar (IST)": day_df.index[-1].strftime("%Y-%m-%d %H:%M"),
            }
        )

    return df, pd.DataFrame(daily_rows)


def main() -> None:
    summary_rows = []
    daily_breakdowns: dict[str, pd.DataFrame] = {}

    for ticker in TICKERS:
        df = fetch_intraday_data(ticker)
        if df.empty:
            print(f"Warning: No data returned for {ticker}")
            continue

        _, daily_df = compute_daily_metrics(df)
        daily_breakdowns[ticker] = daily_df

        latest = daily_df.iloc[-1]
        latest_price = latest["Close"]
        or_high = latest["OR High"]
        or_low = latest["OR Low"]
        current_vwap = latest["VWAP"]

        above_both = bool(
            pd.notna(or_high)
            and pd.notna(current_vwap)
            and latest_price > or_high
            and latest_price > current_vwap
        )

        summary_rows.append(
            {
                "Ticker": ticker,
                "Date": latest["Date"],
                "OR High": round(or_high, 2) if pd.notna(or_high) else None,
                "OR Low": round(or_low, 2) if pd.notna(or_low) else None,
                "Latest Price": round(latest_price, 2),
                "Current VWAP": round(current_vwap, 2) if pd.notna(current_vwap) else None,
                "Above ORH & VWAP": "YES" if above_both else "NO",
            }
        )

    print("\n=== Daily Opening Range & VWAP Breakdown (IST) ===")
    for ticker, daily_df in daily_breakdowns.items():
        print(f"\n--- {ticker} ---")
        formatted = daily_df.copy()
        for col in ["OR High", "OR Low", "Close", "VWAP"]:
            formatted[col] = formatted[col].map(lambda x: f"{x:.2f}" if pd.notna(x) else "N/A")
        print(formatted.to_string(index=False))

    print("\n=== Latest Intraday Summary Table (IST) ===")
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        print(summary_df.to_string(index=False))
    else:
        print("No summary data available.")


if __name__ == "__main__":
    main()
