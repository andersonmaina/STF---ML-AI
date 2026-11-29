"""
Backtest Engine.
Runs out-of-sample bar-by-bar backtest using trade signals from models or rules.
Tracks capital evolution, equity curve, holdout sets, and multiple-testing warnings.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from core.backtest.execution import OrderExecutionSimulator, TradeRecord
from core.backtest.metrics import BacktestMetrics, PerformanceAnalyzer
from core.config import BacktestConfig
from core.logging import log_bus, LogLevel


@dataclass
class BacktestResult:
    config: BacktestConfig
    metrics: BacktestMetrics
    equity_curve: List[float]
    trades: List[TradeRecord]
    holdout_tested: bool = False
    experiments_count: int = 1
    multiple_testing_warning: Optional[str] = None


class BacktestEngine:
    """Executes backtests on out-of-sample data with transaction costs."""

    def __init__(self, config: BacktestConfig):
        self.config = config
        self.simulator = OrderExecutionSimulator(
            spread_pips=config.spread_pips,
            slippage_pips=config.slippage_pips,
            commission_per_lot=config.commission_per_lot,
            pip_value=config.pip_value,
            contract_size=config.contract_size,
            point_size=config.point_size,
        )

    def run_backtest(
        self,
        df_bars: pd.DataFrame,
        signals: np.ndarray,
        labeled_outcomes: Optional[pd.DataFrame] = None,
        experiment_number: int = 1,
    ) -> BacktestResult:
        """
        Executes a backtest on out-of-sample bars.
        Signals: array of 1 (Buy), -1 (Sell), or 0 (Flat).
        If labeled_outcomes (from TripleBarrierLabeler) is supplied, trades exit according
        to simulated triple-barrier touch (TP, SL, or timeout).
        """
        n = len(df_bars)
        if len(signals) != n:
            raise ValueError(f"Length of signals ({len(signals)}) does not match df_bars ({n})")

        capital = self.config.initial_capital
        equity_curve = [capital]
        trades: List[TradeRecord] = []

        if n == 0:
            metrics = PerformanceAnalyzer.calculate_metrics(
                trades=[],
                equity_curve=equity_curve,
                initial_capital=capital,
            )
            return BacktestResult(
                config=self.config,
                metrics=metrics,
                equity_curve=equity_curve,
                trades=[],
                experiments_count=experiment_number,
                multiple_testing_warning="Notice: Backtest executed on 0 bars.",
            )

        closes = df_bars["close"].values
        highs = df_bars["high"].values
        lows = df_bars["low"].values
        timestamps = [ts.strftime("%Y-%m-%d %H:%M") for ts in df_bars.index]

        # In-trade tracker: prevents overlapping simultaneous trades in the single-position backtester
        in_trade = False
        trade_id_counter = 1
        i = 0

        # Normalize signals to plain Python int to avoid numpy dtype equality issues
        signals = np.array([int(s) for s in signals], dtype=int)

        while i < n - 1:
            sig = int(signals[i])
            # Enter on Buy (1) or Sell (-1); skip neutral (0)
            if sig != 0 and not in_trade:
                direction = "long" if sig == 1 else "short"
                entry_time = timestamps[i]
                entry_close = closes[i]

                # Determine exit details from triple-barrier outcome or bar hold
                if labeled_outcomes is not None and i < len(labeled_outcomes):
                    row = labeled_outcomes.iloc[i]
                    bars_to_exit = max(1, int(row.get("bars_to_exit", 10)))
                    raw_exit_lbl = float(row.get("exit_price", closes[min(n - 1, i + bars_to_exit)]))
                    exit_reason = str(row.get("exit_reason", "signal"))
                    sl_dist = abs(entry_close - raw_exit_lbl) if abs(entry_close - raw_exit_lbl) > 0.01 else entry_close * 0.01
                else:
                    bars_to_exit = 10
                    raw_exit_lbl = closes[min(n - 1, i + bars_to_exit)]
                    exit_reason = "timeout"
                    sl_dist = entry_close * 0.01

                raw_exit = raw_exit_lbl
                exit_idx = min(n - 1, i + bars_to_exit)
                exit_time = timestamps[exit_idx]

                # Position sizing
                if self.config.fixed_lot_size:
                    lot_size = self.config.fixed_lot_size
                else:
                    lot_size = self.simulator.calculate_lot_size(
                        capital=capital,
                        risk_pct=self.config.risk_per_trade_pct,
                        sl_distance_price=max(sl_dist, 0.01),
                    )

                # Execute order with spread, slippage, and commission
                fill_entry, fill_exit, spread_c, slip_c = self.simulator.calculate_fill_prices(
                    raw_entry_price=entry_close,
                    raw_exit_price=raw_exit,
                    direction=direction,
                )

                # PnL: short trades profit when price falls
                price_diff = (fill_exit - fill_entry) if direction == "long" else (fill_entry - fill_exit)
                pnl_gross = price_diff * self.config.contract_size * lot_size
                commission = self.config.commission_per_lot * lot_size
                pnl_net = pnl_gross - commission
                risk_base = max(capital * (self.config.risk_per_trade_pct / 100.0), 1.0)
                pnl_r = pnl_net / risk_base

                capital += pnl_net
                equity_curve.append(round(capital, 2))
                in_trade = True

                trade = TradeRecord(
                    trade_id=trade_id_counter,
                    entry_time=entry_time,
                    exit_time=exit_time,
                    direction="long" if sig == 1 else "short",
                    entry_price=round(fill_entry, 2),
                    exit_price=round(fill_exit, 2),
                    lot_size=lot_size,
                    pnl_gross=round(pnl_gross, 2),
                    pnl_net=round(pnl_net, 2),
                    pnl_r=round(pnl_r, 3),
                    commission=round(commission, 2),
                    slippage_cost=round(slip_c * self.config.contract_size * lot_size, 2),
                    spread_cost=round(spread_c * self.config.contract_size * lot_size, 2),
                    exit_reason=exit_reason,
                    bars_held=bars_to_exit,
                )
                trades.append(trade)
                trade_id_counter += 1

                # Advance index past the active trade and re-open for new signals
                i = exit_idx
                in_trade = False
            else:
                i += 1

        # Calculate metrics
        metrics = PerformanceAnalyzer.calculate_metrics(
            trades=trades,
            equity_curve=equity_curve,
            initial_capital=self.config.initial_capital,
        )

        # Multiple testing overfitting warning
        warning = None
        if experiment_number > 20:
            warning = (
                f"Multiple-Testing Warning: Experiment #{experiment_number}. "
                f"With >20 trial iterations on the same data, statistical significance decays "
                f"and risk of p-hacking / false discovery increases substantially."
            )

        log_bus.log(
            stage="backtest",
            message=(
                f"Backtest complete: {metrics.total_trades} trades. "
                f"Win Rate: {metrics.win_rate*100:.1f}%, Profit Factor: {metrics.profit_factor}, "
                f"Sharpe: {metrics.sharpe_ratio}, Max DD: {metrics.max_drawdown_pct}%"
            ),
            total_trades=metrics.total_trades,
            net_pnl=metrics.total_net_pnl,
        )

        return BacktestResult(
            config=self.config,
            metrics=metrics,
            equity_curve=equity_curve,
            trades=trades,
            experiments_count=experiment_number,
            multiple_testing_warning=warning,
        )
