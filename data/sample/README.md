# Sample minute bars

Minute bars for SPY and AAPL covering eight NYSE sessions starting
2024-06-03. `calendar.json` stores the UTC open and close timestamps for
those sessions.

The demo reads these files directly:

```bash
python -m forecast_vol.demo
```

Regenerate with `python scripts/make_sample.py`.
