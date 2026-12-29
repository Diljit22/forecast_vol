# forecast_vol

Minute-level realized-volatility forecasting in Python.

The pipeline builds NYSE-session minute features, defines a forward
realized-variance target, and evaluates persistence, a HAR-style baseline,
and a row-wise feature MLP on a purged chronological split.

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

The demo reads `data/sample/`, builds minute features, trains the MLP, and
prints RMSE and QLIKE for persistence, the HAR-style baseline, and the MLP.
It also writes `reports/demo/time_series.png` for one ticker.

The included sample is a small runnable dataset. It is not a substitute for
a market-data evaluation. Real bars go through `make pipeline`.

## Real bars

```bash
# data/raw/<year>/{stock,etf}/<TICKER>_1m.csv
make pipeline
```

`make pipeline` builds the NYSE calendar, restricts and resamples the raw
bars, writes minute features, then trains and evaluates the same three
models with the purged split. HMM, GCN, EGARCH, and roughness fits are
optional extras. They are not required for the forecast.

Place Polygon-style files as `data/raw/<year>/{stock,etf}/<TICKER>_1m.csv`.
See `data/README`.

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
* **Feature MLP**: a row-wise network that predicts log realized variance and
  returns `exp(log variance)`. Forecasts are finite and non-negative. The
  model does not consume a time window. Training batches stay in
  chronological order.

## Optional research layers

These modules remain in the package. They are not part of the forecast path.

* Wavelet fractal dimension summarizes roughness of the realized-variance
  path.
* Log-RV roughness `H` is estimated from moment scaling of log-RV increments.
* EGARCH fits that land on a boundary are flagged with `garch_boundary` and
  are not treated as clean features.
* The 3-state HMM and rolling GCN are experimental. Their outputs are not
  used by the forecast model.

## Tests

```bash
pytest
```

The suite checks the forward target, train-only scaling, non-negative
forecasts, persistence timing, calendar-free imports, chronological splits,
and the label embargo.

GitHub Actions installs the package on Python 3.12 and runs `pytest`.

## Layout

```
src/forecast_vol/     importable package
configs/              YAML configs
data/sample/          committed minute sample for the demo
tests/                pytest suite
```

## License

MIT. See `LICENSE`.
