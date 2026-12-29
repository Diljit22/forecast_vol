"""Generate the committed minute sample under data/sample/."""

from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sample"
TZ_NY = ZoneInfo("America/New_York")
TZ_UTC = ZoneInfo("UTC")

TICKERS = {
    "SPY": {"price": 520.0, "base_vol": 0.00035, "seed": 11},
    "AAPL": {"price": 192.0, "base_vol": 0.00055, "seed": 29},
}
START = date(2024, 6, 3)
N_DAYS = 8


def trading_days(start: date, n_days: int) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < n_days:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def session_bounds(day: date) -> tuple[int, int]:
    open_dt = datetime.combine(day, time(9, 30), tzinfo=TZ_NY).astimezone(TZ_UTC)
    close_dt = datetime.combine(day, time(16, 0), tzinfo=TZ_NY).astimezone(TZ_UTC)
    return int(open_dt.timestamp() * 1000), int(close_dt.timestamp() * 1000)


def simulate_ticker(ticker: str, spec: dict, days: list[date]) -> pd.DataFrame:
    rng = np.random.default_rng(spec["seed"])
    price = float(spec["price"])
    vol = float(spec["base_vol"])
    rows: list[dict] = []

    for day in days:
        open_ms, close_ms = session_bounds(day)
        # Mild overnight gap, then session returns.
        price *= float(np.exp(rng.normal(0.0, spec["base_vol"] * 4)))
        for t in range(open_ms, close_ms, 60_000):
            shock = float(rng.normal())
            vol = float(
                np.clip(
                    0.90 * vol + 0.10 * spec["base_vol"] * (1.0 + 0.35 * abs(shock)),
                    spec["base_vol"] * 0.4,
                    spec["base_vol"] * 4.0,
                )
            )
            ret = vol * shock
            open_px = price
            close_px = price * float(np.exp(ret))
            high_px = max(open_px, close_px) * (1.0 + abs(rng.normal()) * vol)
            low_px = min(open_px, close_px) * (1.0 - abs(rng.normal()) * vol)
            volume = float(rng.integers(800, 4000))
            dt = datetime.fromtimestamp(t / 1000, tz=TZ_UTC)
            rows.append(
                {
                    "t": t,
                    "datetime": dt.strftime("%Y-%m-%d %H:%M:%S%z"),
                    "open": open_px,
                    "high": high_px,
                    "low": max(low_px, 1e-6),
                    "close": close_px,
                    "volume": volume,
                    "vwap": 0.5 * (open_px + close_px),
                    "trades_count": int(rng.integers(20, 180)),
                }
            )
            price = close_px
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    days = trading_days(START, N_DAYS)
    calendar = {d.isoformat(): list(session_bounds(d)) for d in days}
    (OUT / "calendar.json").write_text(json.dumps(calendar, indent=2) + "\n")

    for ticker, spec in TICKERS.items():
        frame = simulate_ticker(ticker, spec, days)
        frame.to_csv(OUT / f"{ticker}_1m.csv", index=False)
        print(f"wrote {ticker}: {len(frame)} rows")


if __name__ == "__main__":
    main()
