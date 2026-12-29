"""Download Alpaca minute bars into the repo raw-data layout.

Reads APCA_API_KEY_ID and APCA_API_SECRET_KEY from the environment or .env.
Writes data/raw/<year>/{stock,etf}/<TICKER>_1m.csv.
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests

from forecast_vol.paths import repo_path

ETF_TICKERS = {"SPY", "QQQ", "VXX", "IWM", "DIA"}
BASE_URL = "https://data.alpaca.markets/v2/stocks/bars"


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def alpaca_headers() -> dict[str, str]:
    key = os.environ.get("APCA_API_KEY_ID", "").strip()
    secret = os.environ.get("APCA_API_SECRET_KEY", "").strip()
    if not key or not secret:
        raise SystemExit(
            "Missing APCA_API_KEY_ID or APCA_API_SECRET_KEY. "
            "Put them in .env or the environment."
        )
    return {
        "APCA-API-KEY-ID": key,
        "APCA-API-SECRET-KEY": secret,
    }


def fetch_symbol(
    symbol: str,
    start: str,
    end: str,
    headers: dict[str, str],
) -> pd.DataFrame:
    rows: list[dict] = []
    params = {
        "symbols": symbol,
        "timeframe": "1Min",
        "start": f"{start}T00:00:00Z",
        "end": f"{end}T23:59:59Z",
        "limit": 10000,
        "adjustment": "raw",
        "feed": "sip",
        "sort": "asc",
    }
    page_token = None
    while True:
        if page_token:
            params["page_token"] = page_token
        elif "page_token" in params:
            del params["page_token"]
        for attempt in range(6):
            response = requests.get(
                BASE_URL, headers=headers, params=params, timeout=60
            )
            if response.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            if response.status_code >= 400:
                raise SystemExit(
                    f"Alpaca request failed for {symbol}: "
                    f"{response.status_code} {response.text[:300]}"
                )
            break
        else:
            raise SystemExit(f"Alpaca rate limit persisted for {symbol}")

        payload = response.json()
        for bar in payload.get("bars", {}).get(symbol, []):
            ts = datetime.fromisoformat(bar["t"].replace("Z", "+00:00"))
            rows.append(
                {
                    "t": int(ts.timestamp() * 1000),
                    "datetime": ts.astimezone(UTC).strftime(
                        "%Y-%m-%d %H:%M:%S%z"
                    ),
                    "open": bar["o"],
                    "high": bar["h"],
                    "low": bar["l"],
                    "close": bar["c"],
                    "volume": bar["v"],
                    "vwap": bar.get("vw", (bar["o"] + bar["c"]) / 2),
                    "trades_count": bar.get("n", 0),
                }
            )
        page_token = payload.get("next_page_token")
        if not page_token:
            break
        time.sleep(0.35)

    if not rows:
        raise SystemExit(f"no bars returned for {symbol}")
    frame = pd.DataFrame(rows).drop_duplicates("t").sort_values("t")
    return frame.reset_index(drop=True)


def write_ticker(frame: pd.DataFrame, symbol: str) -> None:
    frame = frame.copy()
    frame["year"] = pd.to_datetime(frame["t"], unit="ms", utc=True).dt.year
    asset = "etf" if symbol.upper() in ETF_TICKERS else "stock"
    for year, group in frame.groupby("year"):
        out_dir = repo_path("data", "raw", str(int(year)), asset)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{symbol.upper()}_1m.csv"
        group.drop(columns=["year"]).to_csv(out_path, index=False)
        print(f"wrote {out_path} ({len(group)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser("Download Alpaca minute bars")
    parser.add_argument(
        "--tickers",
        default="SPY,QQQ,VXX,AAPL,AMZN,GOOGL,META,MSFT,NFLX,NVDA,TSLA",
    )
    parser.add_argument("--start", default="2026-01-02")
    parser.add_argument("--end", default="2026-12-28")
    args = parser.parse_args()

    load_dotenv(repo_path(".env"))
    headers = alpaca_headers()
    for symbol in [s.strip().upper() for s in args.tickers.split(",") if s.strip()]:
        print(f"downloading {symbol} {args.start} -> {args.end}")
        frame = fetch_symbol(symbol, args.start, args.end, headers)
        write_ticker(frame, symbol)


if __name__ == "__main__":
    main()
