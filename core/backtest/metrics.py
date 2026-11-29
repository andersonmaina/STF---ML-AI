"""
Performance Metrics and Statistics.
Calculates:
- Sharpe Ratio (annualized)
- Sortino Ratio
- Maximum Drawdown (absolute and percentage)
- Profit Factor
- Win Rate & Loss Rate
- Expectancy (in R and in currency)
- Per-Year and Per-Session Breakdown
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from core.backtest.execution import TradeRecord


@dataclass
class BacktestMetrics:
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    expectancy_r: float = 0.0
    expectancy_cash: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown_cash: float = 0.0
    max_drawdown_pct: float = 0.0
    total_net_pnl: float = 0.0
    return_on_capital_pct: float = 0.0
    total_commissions: float = 0.0
    avg_trade_bars: float = 0.0
    per_year: Dict[str, Dict[str, float]] = field(default_factory=dict)
    per_session: Dict[str, Dict[str, float]] = field(default_factory=dict)

    @property
    def max_drawdown_dollars(self) -> float:
        return self.max_drawdown_cash


class PerformanceAnalyzer:
    """Analyzes trade series and generates comprehensive stats."""

    @staticmethod
    def calculate_metrics(
        trades: List[TradeRecord],
        equity_curve: List[float],
        initial_capital: float = 10_000.0,
        risk_free_rate: float = 0.0,
    ) -> BacktestMetrics:
        if not trades:
            return BacktestMetrics()

        pnls = np.array([t.pnl_net for t in trades])
        pnl_rs = np.array([t.pnl_r for t in trades])
        wins = pnls[pnls > 0]
        losses = pnls[pnls < 0]

        n_trades = len(trades)
        n_wins = len(wins)
        n_losses = len(losses)
        win_rate = round(n_wins / n_trades, 4) if n_trades > 0 else 0.0

        gross_profit = float(np.sum(wins)) if n_wins > 0 else 0.0
        gross_loss = abs(float(np.sum(losses))) if n_losses > 0 else 0.0
        profit_factor = round(gross_profit / gross_loss, 3) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

        expectancy_r = round(float(np.mean(pnl_rs)), 3) if len(pnl_rs) > 0 else 0.0
        expectancy_cash = round(float(np.mean(pnls)), 2) if len(pnls) > 0 else 0.0
        total_pnl = float(np.sum(pnls))
        total_comm = float(sum(t.commission for t in trades))
        avg_bars = round(float(np.mean([t.bars_held for t in trades])), 1)

        # Drawdown calculation
        eq = np.array(equity_curve)
        peak = np.maximum.accumulate(eq)
        drawdowns = peak - eq
        drawdown_pcts = drawdowns / peak
        max_dd_cash = round(float(np.max(drawdowns)), 2)
        max_dd_pct = round(float(np.max(drawdown_pcts) * 100), 2)

        # Sharpe & Sortino (per-trade return annualized to ~250 trading days, assuming ~200 trades/yr)
        trade_returns = pnls / initial_capital
        mean_ret = np.mean(trade_returns)
        std_ret = np.std(trade_returns, ddof=1) if len(trade_returns) > 1 else 1e-6
        ann_factor = np.sqrt(250)

        sharpe = round(float((mean_ret / (std_ret or 1e-6)) * ann_factor), 3)

        downside_returns = trade_returns[trade_returns < 0]
        downside_std = np.std(downside_returns, ddof=1) if len(downside_returns) > 1 else 1e-6
        sortino = round(float((mean_ret / (downside_std or 1e-6)) * ann_factor), 3)

        ret_on_cap = round((total_pnl / initial_capital) * 100, 2)

        # Per-year breakdown
        per_year: Dict[str, Dict[str, float]] = {}
        for t in trades:
            year = t.entry_time[:4]
            if year not in per_year:
                per_year[year] = {"trades": 0, "pnl": 0.0, "wins": 0}
            per_year[year]["trades"] += 1
            per_year[year]["pnl"] += t.pnl_net
            if t.pnl_net > 0:
                per_year[year]["wins"] += 1

        for yr, d in per_year.items():
            d["win_rate"] = round(d["wins"] / d["trades"], 3) if d["trades"] > 0 else 0.0
            d["pnl"] = round(d["pnl"], 2)

        return BacktestMetrics(
            total_trades=n_trades,
            winning_trades=n_wins,
            losing_trades=n_losses,
            win_rate=win_rate,
            profit_factor=profit_factor,
            expectancy_r=expectancy_r,
            expectancy_cash=expectancy_cash,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown_cash=max_dd_cash,
            max_drawdown_pct=max_dd_pct,
            total_net_pnl=round(total_pnl, 2),
            return_on_capital_pct=ret_on_cap,
            total_commissions=round(total_comm, 2),
            avg_trade_bars=avg_bars,
            per_year=per_year,
        )
