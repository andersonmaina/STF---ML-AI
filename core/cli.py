"""
Strategy Finder - Command Line Interface (CLI).
Allows running all discovery pipeline operations headless from the command line:
- Run built-in preset end-to-end
- Generate synthetic data
- Import CSV/Parquet data
- Build and inspect datasets
- Train models
- Run backtests
- Evaluate direct indicator rules
"""

import argparse
import sys
from typing import List, Optional

from core.backtest.engine import BacktestEngine
from core.config import BacktestConfig, DatasetConfig, FeatureConfig, LabelConfig, ModelConfig
from core.data.generator import SyntheticGoldGenerator
from core.data.storage import DataStorage
from core.data.validator import DataValidator
from core.datasets.builder import DatasetBuilder
from core.logging import log_bus, LogLevel
from core.models.indicator_predictor import IndicatorPredictor
from core.models.registry import model_registry
from core.project.preset import preset_manager
from core.project.runner import PipelineRunner


def cmd_list_presets(args: argparse.Namespace) -> None:
    presets = preset_manager.list_presets()
    print("\n--- Available Instrument Presets ---")
    for p in presets:
        preset = preset_manager.load_preset(p)
        print(f"  * {p:<10} - {preset.name} (TF: {preset.default_timeframe})")
    print()


def cmd_run_preset(args: argparse.Namespace) -> None:
    preset_name = args.preset or "XAUUSD"
    print(f"\n[CLI] Running preset '{preset_name}' end-to-end...")
    preset = preset_manager.load_preset(preset_name)
    runner = PipelineRunner()
    result = runner.run_from_preset(preset)
    print("\n" + "=" * 60)
    print("BACKTEST RESULTS (OUT-OF-SAMPLE)")
    print("=" * 60)
    m = result.backtest.metrics
    print(f"Total Trades:       {m.total_trades}")
    print(f"Win Rate:           {m.win_rate * 100:.2f}% ({m.winning_trades} wins, {m.losing_trades} losses)")
    print(f"Profit Factor:      {m.profit_factor}")
    print(f"Expectancy (R):     {m.expectancy_r} R")
    print(f"Sharpe Ratio:       {m.sharpe_ratio}")
    print(f"Max Drawdown:       {m.max_drawdown_pct}% (${m.max_drawdown_cash})")
    print(f"Net PnL:            ${m.total_net_pnl}")
    print(f"Commissions:        ${m.total_commissions}")
    print("=" * 60)


def cmd_generate_data(args: argparse.Namespace) -> None:
    symbol = args.symbol or "XAUUSD"
    tf = args.timeframe or "M15"
    bars = args.bars or 2000
    print(f"\n[CLI] Generating {bars} synthetic bars for {symbol} {tf}...")
    gen = SyntheticGoldGenerator(seed=args.seed or 42)
    df = gen.fetch_bars(symbol=symbol, timeframe=tf)
    storage = DataStorage()
    entry = storage.save_dataset(df, symbol, tf)
    print(f"Saved dataset: {entry.dataset_id} ({entry.rows} bars) to {entry.file_path}\n")


def cmd_list_catalog(args: argparse.Namespace) -> None:
    storage = DataStorage()
    catalog = storage.list_datasets()
    print("\n--- Data Library Catalog ---")
    if not catalog:
        print("  (Catalog is empty)")
    for entry in catalog:
        print(f"  * {entry.dataset_id:<30} {entry.rows:>6} bars | {entry.start[:10]} -> {entry.end[:10]}")
    print()


def cmd_evaluate_rule(args: argparse.Namespace) -> None:
    """Evaluate indicator as predictor rule directly."""
    print(f"\n[CLI] Evaluating Indicator Rule: {args.feature} {args.op} {args.threshold}...")
    storage = DataStorage()
    df = storage.load_dataset(args.symbol or "XAUUSD", args.timeframe or "M15")
    if df is None:
        print(f"No data found for {args.symbol}. Generating synthetic data first...")
        df = SyntheticGoldGenerator().fetch_bars()

    # Build dataset with requested feature + triple barrier label
    ds_config = DatasetConfig(
        features=[FeatureConfig(name=args.feature, params={})],
        label=LabelConfig(),
    )
    builder = DatasetBuilder(ds_config)
    prepared = builder.build(df)

    predictor = IndicatorPredictor(
        feature_name=args.feature,
        operator_str=args.op,
        threshold=args.threshold,
        signal_direction=1,
    )
    test_preds = predictor.predict(prepared.splits.X_test)

    test_bars = df.loc[prepared.splits.X_test.index]
    test_outcomes = prepared.full_labeled_df.loc[prepared.splits.X_test.index]

    bt = BacktestEngine(BacktestConfig()).run_backtest(
        df_bars=test_bars,
        signals=test_preds,
        labeled_outcomes=test_outcomes,
    )

    m = bt.metrics
    print("\n" + "=" * 60)
    print(f"INDICATOR RULE RESULT: {args.feature} {args.op} {args.threshold}")
    print("=" * 60)
    print(f"Trades:        {m.total_trades}")
    print(f"Win Rate:      {m.win_rate * 100:.1f}%")
    print(f"Profit Factor: {m.profit_factor}")
    print(f"Expectancy:    {m.expectancy_r} R")
    print(f"Net PnL:       ${m.total_net_pnl}")
    print("=" * 60)


def cmd_create_indicator(args: argparse.Namespace) -> None:
    """Create and hot-reload a custom indicator (formula or python snippet)."""
    from core.features.formula import SafeFormulaEngine
    from core.features.leakage import LeakageGuard
    from core.features.registry import feature_registry

    name = args.name.strip()
    if args.formula:
        print(f"\n[CLI] Creating formula indicator '{name}' with formula: {args.formula}")
        code = (
            f"# Custom Formula Plugin: {name}\n"
            f"from core.features.formula import SafeFormulaEngine\n\n"
            f"def feature(df, **params):\n"
            f"    engine = SafeFormulaEngine(df)\n"
            f"    return engine.evaluate('{args.formula}')\n"
        )
        file_path = feature_registry.plugin_loader.save_snippet_plugin(name, code)
        feature_registry.reload_plugins()
        print(f"Successfully saved and registered formula indicator '{name}' to {file_path}!")

    elif args.snippet_file:
        from pathlib import Path
        src = Path(args.snippet_file)
        if not src.exists():
            print(f"Error: file '{src}' does not exist.")
            return
        code = src.read_text(encoding="utf-8")
        LeakageGuard.check_negative_shifts_in_code(code)
        file_path = feature_registry.plugin_loader.save_snippet_plugin(name, code)
        feature_registry.reload_plugins()
        print(f"Successfully saved and registered python plugin '{name}' to {file_path}!")
    else:
        print("Error: Specify either --formula or --snippet-file")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="strategy-finder",
        description="Strategy Finder: Desktop Discovery Engine for Quantitative Trading Strategies",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # run-preset
    p_run = subparsers.add_parser("run-preset", help="Run an instrument preset end-to-end")
    p_run.add_argument("--preset", default="XAUUSD", help="Preset name (default: XAUUSD)")

    # list-presets
    subparsers.add_parser("list-presets", help="List available instrument presets")

    # generate-data
    p_gen = subparsers.add_parser("generate-data", help="Generate synthetic bar data")
    p_gen.add_argument("--symbol", default="XAUUSD", help="Symbol (default: XAUUSD)")
    p_gen.add_argument("--timeframe", default="M15", help="Timeframe (default: M15)")
    p_gen.add_argument("--bars", type=int, default=2000, help="Number of bars")
    p_gen.add_argument("--seed", type=int, default=42, help="Random seed")

    # list-catalog
    subparsers.add_parser("list-catalog", help="List saved datasets in data library")

    # evaluate-rule
    p_rule = subparsers.add_parser("evaluate-rule", help="Evaluate indicator as predictor directly")
    p_rule.add_argument("--feature", default="rsi", help="Indicator name (default: rsi)")
    p_rule.add_argument("--op", default="<", choices=["<", "<=", ">", ">=", "=="], help="Operator")
    p_rule.add_argument("--threshold", type=float, default=30.0, help="Threshold value")
    p_rule.add_argument("--symbol", default="XAUUSD", help="Symbol")
    p_rule.add_argument("--timeframe", default="M15", help="Timeframe")

    # create-indicator
    p_ind = subparsers.add_parser("create-indicator", help="Create a custom indicator (formula or snippet)")
    p_ind.add_argument("--name", required=True, help="Indicator name")
    p_ind.add_argument("--formula", help="Formula expression (e.g., '(close - ema(50)) / atr(14)')")
    p_ind.add_argument("--snippet-file", help="Path to python file defining def feature(df, **params)")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    dispatch = {
        "run-preset": cmd_run_preset,
        "list-presets": cmd_list_presets,
        "generate-data": cmd_generate_data,
        "list-catalog": cmd_list_catalog,
        "evaluate-rule": cmd_evaluate_rule,
        "create-indicator": cmd_create_indicator,
    }

    cmd_func = dispatch.get(args.command)
    if cmd_func:
        cmd_func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
