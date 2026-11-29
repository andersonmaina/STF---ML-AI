# Strategy Finder (XaU-ML)

A desktop discovery engine in Python (customtkinter/tkinter shell) for quantitative trading strategies.

## Architectural Rule
Strict headless core package (`core/`) with **zero UI imports**, and a thin UI on top (`ui/`). Everything is runnable from the Command Line Interface (CLI) or scriptable in Python.

## Core Pipeline
$$\text{Data} \longrightarrow \text{Features} \longrightarrow \text{Labels} \longrightarrow \text{Dataset} \longrightarrow \text{Model} \longrightarrow \text{Out-of-Sample Backtest}$$

- **Data Manager**: CSV/Parquet import, LRU in-memory cache, gap/bad-bar validation, Parquet storage with catalog metadata.
- **Feature Engine**: Built-in vectorized indicators, safe AST formula evaluator (whitelist, no eval), hot-reloadable Python snippet plugins in `plugins/features/`, and an explicit **Leakage Guard** preventing negative shifts and future lookahead.
- **Label Engine**: Fixed Horizon and Triple Barrier (TP/SL outcome with ATR multiples, timeout barrier, conservative same-bar resolution, and spread/slippage costs). Strict separation layer prevents labels from leaking into feature matrices.
- **Dataset Builder**: Strictly time-ordered train/val/test splits, purge/embargo gap to prevent overlapping label leakage, train-only scalers, and correlation filtering.
- **Model Engine**: Random Forest, Logistic Regression, and direct "Indicator as Predictor" rule evaluations.
- **Backtest Engine**: Event simulator with spread, slippage, commission per lot, and contract sizing. Produces equity curves, drawdowns, Sharpe, Sortino, profit factor, win rate, and expectancy.
- **Instrument Presets**: Built-in `XAUUSD.json` gold preset (100 oz contract, M15 timeframe, gold sessions, ATR labels).

---

## CLI Usage

Run the standard XAUUSD preset end-to-end:
```bash
python -m core.cli run-preset --preset XAUUSD
```

Generate synthetic bars:
```bash
python -m core.cli generate-data --symbol XAUUSD --timeframe M15 --bars 2000
```

List catalog datasets:
```bash
python -m core.cli list-catalog
```

Evaluate an indicator rule directly against outcomes:
```bash
python -m core.cli evaluate-rule --feature rsi --op "<" --threshold 30.0
```

Run test suite:
```bash
pytest tests/
```
