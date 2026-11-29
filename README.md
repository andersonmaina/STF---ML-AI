# XaU-ML — Gold Strategy Finder

A desktop application for researching, building, and testing machine-learning-based trading strategies on XAUUSD (Gold) M15 data. The UI runs on CustomTkinter; the analytical core is a pure-Python headless package with no UI dependency.

---

## Requirements

| Dependency | Version | Notes |
|---|---|---|
| Python | 3.11 – 3.13 | Windows 10/11 |
| customtkinter | ≥ 5.2 | UI framework |
| pandas | ≥ 2.0 | Data handling |
| numpy | ≥ 1.26 | Numerics |
| scikit-learn | ≥ 1.4 | ML models |
| matplotlib | ≥ 3.8 | Embedded charts |
| xgboost | ≥ 2.0 | Optional — XGBoost model |
| lightgbm | ≥ 4.0 | Optional — LightGBM model |
| MetaTrader5 | ≥ 5.0 | Optional — live MT5 download |

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/andersonmaina/STF---ML-AI.git
cd STF---ML-AI

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the application
py main.py
```

> The application stores cached data in `cache/` and MT5 credentials in `cache/mt5_credentials.json`. Both directories are gitignored.

---

## Quick Start

```bash
py main.py
```

The application opens to the **Data** tab. The typical workflow is:

1. **Data** — Load or generate a dataset.
2. **Features** — Select and compute technical indicators.
3. **Rules** — Optionally add rule-based pre-filters using the visual canvas.
4. **Labels** — Apply a labeling scheme (Triple Barrier or Fixed Horizon).
5. **Dataset** — Review the assembled feature matrix and label distribution.
6. **Model** — Choose and train an ML model.
7. **Test** — Run a backtest or walk-forward validation on the trained model.
8. **Live** — Load a saved model and stream real-time predictions from MT5.
9. **Experiments** — Compare results across runs.
10. **Logs** — View structured application logs.
11. **Settings** — Configure MT5 credentials and application preferences.

---

## Tab Reference

### Data
- Load datasets from local CSV / Parquet files.
- Generate synthetic XAUUSD bars (Brownian motion with session volatility).
  - Date picker lets you anchor the generated series to a specific start date.
- Download live historical bars directly from a connected MetaTrader 5 terminal.
  - Supports *Last N Bars* mode and *Date Range* mode (Year / Month / Day selectors).
  - Live download progress bar with status messages.
- Validate any loaded dataset: gap detection, NaN counts, OHLC integrity checks.

### Features
- Select from built-in indicators: SMA, EMA, RSI, MACD, ATR, Bollinger Bands, Stochastic, ADX, VWAP, session tags, candle features, rolling statistics, and more.
- Write custom formula indicators using a safe expression language (`close`, `open`, `high`, `low`, `volume`, `rsi(14)`, `ema(20)`, etc.).
- Load plugin features from `plugins/features/` (drop in a `.py` file — no restart required).

### Rules
- Visual node-based canvas for building rule conditions (e.g., RSI > 70, EMA crossover).
- Wire conditions together with AND/OR operators.
- Export the compiled rule set to JSON or as a predictor object for use in the Model tab.

### Labels
- **Triple Barrier**: label each bar as Win (+1), Loss (−1), or Neutral (0) based on configurable take-profit and stop-loss ATR multiples and a maximum holding period.
- **Fixed Horizon**: label based on N-bar forward return sign or magnitude.
- Review label distribution and class balance statistics.

### Dataset
- Merge features and labels into a single training matrix.
- Apply train/test splits.
- Review correlation statistics and missing-value diagnostics.

### Model
- Supported models: Logistic Regression, Random Forest, XGBoost, LightGBM, Indicator Rule (rule-based baseline).
- Configure hyperparameters via the UI.
- Train and evaluate in-sample.

### Test
- **Backtest**: single train/test split with equity curve, Sharpe ratio, win rate, profit factor, and max drawdown.
- **Walk-Forward**: rolling or expanding window validation across multiple folds.
- View fold-by-fold equity curves and performance tables.

### Live
- Connect to MetaTrader 5 and poll real-time M15 bars.
- Load a previously trained model (pickle or joblib format).
- View live feature computation and model prediction (Buy / Sell / Hold signal) on each new bar.
- Confidence score and raw probability display.

### Experiments
- Compare metrics across multiple saved experiment runs.
- Filter and sort by Sharpe ratio, accuracy, win rate, or other metrics.

### Logs
- Structured event log with timestamp, level (INFO / WARNING / ERROR / DEBUG), component, and message.
- Filter by log level. Clear log on demand.

### Settings
- **MT5 Connection**: Enter your broker Login, Password, and Server. Credentials are saved locally to `cache/mt5_credentials.json` (not committed to version control).
- **Theme**: Switch between light and dark mode.
- **Preset**: Select the active symbol/timeframe preset (default: XAUUSD M15).

---

## CLI Usage

The headless core exposes a command-line interface:

```bash
py -m core.cli --help
```

Example — run a full pipeline from the command line:

```bash
py -m core.cli run \
  --preset XAUUSD \
  --source synthetic \
  --n-bars 4000 \
  --features rsi,ema,atr,vwap \
  --labeler triple_barrier \
  --model random_forest \
  --output results/run_001.json
```

---

## Configuration

### Presets
Presets define symbol/timeframe defaults and are stored in `core/presets/`. The default preset is `XAUUSD` (Gold / US Dollar, M15).

To add a new preset, create `core/presets/<name>.json`:
```json
{
  "name": "EURUSD",
  "symbol": "EURUSD",
  "timeframe": "M15",
  "pip_size": 0.0001,
  "spread_pips": 0.3
}
```

### MT5 Credentials
Stored in `cache/mt5_credentials.json` after first login via the Settings tab:
```json
{
  "login": 123456,
  "password": "••••••••",
  "server": "BrokerName-Live"
}
```
This file is listed in `.gitignore` and is never committed.

---

## Architecture

```
XaU-ML/
├── main.py                  # Application entry point
├── core/                    # Headless analytical package (no UI imports)
│   ├── data/                # Data sources: CSV, MT5, synthetic generator
│   ├── features/            # Built-in indicators, formula engine, registry
│   ├── labeling/            # Triple Barrier and Fixed Horizon labelers
│   ├── models/              # ML model wrappers and registry
│   ├── backtest/            # Backtesting engine and metrics
│   ├── walk_forward/        # Walk-forward validation engine
│   ├── presets/             # Symbol/timeframe preset definitions
│   ├── pipeline.py          # End-to-end pipeline runner
│   └── cli.py               # Command-line interface
├── ui/                      # CustomTkinter UI (imports from core only)
│   ├── app.py               # Main window and tab container
│   ├── tabs/                # One module per tab
│   ├── theme.py             # Design tokens (colors, fonts)
│   ├── tooltip.py           # Tooltip helper
│   └── state.py             # Shared application state (AppState)
├── plugins/
│   └── features/            # Drop custom indicator .py files here
├── tests/                   # pytest suite (66 tests)
└── cache/                   # Runtime cache — gitignored
```

**Separation of concerns**: `core/` never imports from `ui/`. All shared state is managed through `ui/state.AppState` on the UI side.

---

## Extending

### Custom Indicators (Plugin)
Drop a `.py` file into `plugins/features/`. The module must expose a function with the signature:

```python
import pandas as pd

def my_indicator(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    # df has columns: open, high, low, close, volume
    # Return a DataFrame with one or more new columns
    result = df["close"].rolling(10).mean()
    return pd.DataFrame({"my_ma_10": result}, index=df.index)
```

The Features tab's "Reload Plugins" button picks it up without restarting the application.

### Formula Language
The formula tab accepts expressions evaluated in a sandboxed environment:

```
rsi(14) > 70
ema(20) - ema(50)
(high - low) / close
vwap(anchor='D')
```

Available names: `open`, `high`, `low`, `close`, `volume`, plus all registered indicator names called with their parameters.

---

## Running Tests

```bash
py -m pytest tests/ -v
```

Expected output: **66 passed**.

---

## License

MIT. See `LICENSE` for details.
