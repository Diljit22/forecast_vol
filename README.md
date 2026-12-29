# forecast_vol

Minute-level realized-volatility forecasting in Python.

The pipeline builds NYSE-session minute features, defines a forward
realized-variance target, and evaluates persistence, a HAR-style baseline,
and a HAR-MLP forecast on a purged chronological split.

A small committed sample is included so the demo can be run without
downloading market data. A real-bar study uses the same protocol through
`make pipeline`.

## Install

Use Python 3.12. The package requires `>=3.12,<3.14`.

```bash
git clone https://github.com/Diljit22/forecast_vol.git
cd forecast_vol
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

`make dev-install` runs the same editable install, including pytest and Ruff.

## Demo

```bash
python -m forecast_vol.demo
```

The demo reads `data/sample/`, builds minute features, trains the HAR-MLP
forecast, and prints RMSE and QLIKE for persistence, the HAR-style baseline,
and the HAR-MLP forecast.
It also writes `reports/demo/time_series.png` for one ticker.

The included sample is a small runnable dataset. On that sample the
HAR-style baseline can still win. Real bars go through `make pipeline`.

## Real bars

```bash
cp .env.example .env
# fill APCA_API_KEY_ID and APCA_API_SECRET_KEY
python scripts/download_alpaca.py
make pipeline
```

`download_alpaca.py` writes Alpaca SIP minute bars to
`data/raw/<year>/{stock,etf}/<TICKER>_1m.csv`. `make pipeline` then builds
the NYSE calendar, restricts and resamples the raw bars, writes minute
features, and trains and evaluates the same three models with the purged
split. The forecast path uses HAR windows, SPY/QQQ market state when those
tickers are present, rolling correlation to SPY, and a train-fitted
volatility regime. A full GCN embedding is not used.

See `data/README` for the file layout.

## Target, features, and split

At minute `t`, features may use information through the close of bar `t`.

The target is defined per ticker and session:

```
rv_fwd[t] = sum_{k=1}^{30} log_ret[t+k]^2
```

The last 30 minutes of each session are dropped because the future window is
incomplete. The feature window and the target window do not overlap.

Contemporaneous `rv` is the trailing 5-minute realized variance and is kept
as a persistence feature. Raw timestamp `t` and raw OHLC prices are excluded
from the neural feature matrix. GNN embedding columns are not used.

The split is chronological on unique timestamps: train, then validation, then
test. After that split, training rows whose label uses a validation timestamp
are dropped, and validation rows whose label uses a test timestamp are
dropped. That 30-minute purge is the embargo for the overlapping forward
window.

The median imputer and `StandardScaler` are fit on training rows only.
Persistence and HAR features for a later row may use earlier bars from the
same session, because those returns are known at the forecast time.

RMSE is computed on the variance scale. QLIKE is

```
mean(rv_fwd / forecast - log(rv_fwd / forecast) - 1)
```

with a small positive floor on both series. The demo also reports a
non-overlapping test subset, because adjacent minute rows share most of the
same 30-minute target window.

## Models

* **Persistence**: trailing 30-minute realized variance.
* **HAR-style**: OLS of `rv_fwd` on trailing 5-, 30-, and 120-minute realized
  variance.
* **HAR-MLP**: a row-wise network that predicts log realized variance from
  the minute features plus the HAR forecast, market features, SPY
  correlation, and a train-fitted volatility regime. The published forecast
  is a validation-chosen blend of that network and the HAR-style baseline.
  Forecasts are finite and non-negative. Training batches stay in
  chronological order.

## Optional research layers

These modules remain in the package.

* Wavelet fractal dimension summarizes roughness of the realized-variance
  path.
* Log-RV roughness `H` is estimated from moment scaling of log-RV increments.
* EGARCH fits that land on a boundary are flagged with `garch_boundary` and
  are not treated as clean features.
* The rolling GCN remains experimental and is not used by the forecast model.
* Volatility regimes used by the forecast are fit on the training split only
  and assigned from the current bar, so later minutes cannot relabel earlier
  ones.

## Real-bar result

On 2026 minute bars for the 11-ticker universe, with the purged split:

| model | RMSE | QLIKE |
| --- | ---: | ---: |
| persistence | 5.38e-05 | 0.227 |
| HAR-style | 4.97e-05 | 0.207 |
| HAR-MLP | 5.07e-05 | 0.193 |

HAR-style has the lowest RMSE. HAR-MLP has the lowest QLIKE, which is the
loss used for variance forecasts. The sample demo is a smaller dataset and
is not a substitute for this table.

## Tests

```bash
pytest
```

The suite checks the forward target, train-only scaling, non-negative
forecasts, persistence timing, calendar-free imports, chronological splits,
the label embargo, and causal regime labels.

GitHub Actions installs the package on Python 3.12 and runs `pytest`.

## Layout

```
src/forecast_vol/     importable package
configs/              YAML configs
data/sample/          committed minute sample for the demo
scripts/              Alpaca download helper
tests/                pytest suite
```

## License

MIT. See `LICENSE`.
