"""
Triple Barrier Labeling Engine (TP/SL outcome).
Simulates barrier touches forward in time:
- Upper Barrier: Take Profit (TP)
- Lower Barrier: Stop Loss (SL)
- Vertical Barrier: Timeout holding duration (e.g. 50 bars)

Configurable options:
- Barrier type: ATR multiple (default), fixed points/pips, or percentage
- Direction: Long, Short, or Both
- Same-bar conflict rule: Conservative SL (default: assumes worst case where SL is hit first)
  or Optimistic TP
- Transaction costs: spread and slippage deducted from outcomes
- Outputs:
  * label: 1 (Win/TP), -1 (Loss/SL), 0 (Timeout)
  * pnl_r: outcome normalized in units of Risk (R)
  * exit_price, bars_to_exit, exit_reason ('tp', 'sl', 'timeout')
"""

from typing import Dict
import numpy as np
import pandas as pd

from core.config import BarrierType, SameBarConflictRule, TripleBarrierConfig
from core.features.builtins import calc_atr
from core.labels.base import LabelResult
from core.logging import log_bus, LogLevel


class TripleBarrierLabeler:
    """Computes Triple-Barrier labels (TP / SL / Timeout) on historical OHLC data."""

    def __init__(self, config: TripleBarrierConfig):
        self.config = config

    def create_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convenience alias returning the labeled DataFrame directly."""
        return self.compute(df).df

    def compute(self, df: pd.DataFrame) -> LabelResult:
        n = len(df)
        if n == 0:
            return LabelResult(df=pd.DataFrame(), distribution={}, class_balance={}, summary="Empty DataFrame")

        highs = df["high"].values
        lows = df["low"].values
        closes = df["close"].values
        opens = df["open"].values

        # Calculate barrier distances (SL distance and TP distance)
        if self.config.barrier_type == BarrierType.ATR_MULTIPLE:
            atr_s = calc_atr(df, period=self.config.atr_period)[f"atr_{self.config.atr_period}"].values
            # Handle warmup NaNs by backfilling with first valid
            if np.isnan(atr_s[0]):
                valid_idx = np.where(~np.isnan(atr_s))[0]
                first_val = atr_s[valid_idx[0]] if len(valid_idx) > 0 else 1.0
                atr_s[: valid_idx[0] if len(valid_idx) > 0 else 0] = first_val
            sl_dist = atr_s * self.config.sl_atr_mult
            tp_dist = atr_s * self.config.tp_atr_mult

        elif self.config.barrier_type == BarrierType.FIXED_POINTS:
            sl_dist = np.full(n, self.config.sl_points * 0.01)  # 0.01 point scale
            tp_dist = np.full(n, self.config.tp_points * 0.01)

        else:  # PERCENTAGE
            sl_dist = closes * self.config.sl_pct
            tp_dist = closes * self.config.tp_pct

        timeout = self.config.timeout_bars
        same_bar_rule = self.config.same_bar_rule
        spread_cost = (self.config.spread_pips * 0.1) if self.config.include_costs else 0.0
        slippage_cost = (self.config.slippage_pips * 0.1) if self.config.include_costs else 0.0
        total_friction = spread_cost + slippage_cost

        labels = np.zeros(n, dtype=int)
        pnl_r = np.zeros(n, dtype=float)
        exit_prices = np.full(n, np.nan, dtype=float)
        bars_to_exit = np.zeros(n, dtype=int)
        exit_reasons = [""] * n

        # For long trades (primary direction):
        # Entry at close of bar i.
        # Barriers:
        # TP price = entry + tp_dist[i]
        # SL price = entry - sl_dist[i]
        for i in range(n):
            entry = closes[i]
            sl_d = sl_dist[i]
            tp_d = tp_dist[i]
            if np.isnan(sl_d) or sl_d <= 0 or np.isnan(tp_d) or tp_d <= 0:
                labels[i] = 0
                exit_reasons[i] = "nan"
                continue

            tp_target = entry + tp_d
            sl_target = entry - sl_d

            hit = False
            max_future = min(n, i + 1 + timeout)

            for j in range(i + 1, max_future):
                bar_high = highs[j]
                bar_low = lows[j]
                bar_len = j - i

                tp_hit = bar_high >= tp_target
                sl_hit = bar_low <= sl_target

                if tp_hit and sl_hit:
                    # Same bar conflict!
                    if same_bar_rule == SameBarConflictRule.CONSERVATIVE_SL:
                        # Assume SL touched first
                        labels[i] = -1
                        exit_prices[i] = sl_target - slippage_cost
                        bars_to_exit[i] = bar_len
                        exit_reasons[i] = "sl"
                        # Net return in R: loss is -1.0 R minus friction in R
                        pnl_r[i] = -1.0 - (total_friction / sl_d)
                    else:
                        # Optimistic TP
                        labels[i] = 1
                        exit_prices[i] = tp_target - slippage_cost
                        bars_to_exit[i] = bar_len
                        exit_reasons[i] = "tp"
                        pnl_r[i] = (tp_d - total_friction) / sl_d
                    hit = True
                    break

                elif sl_hit:
                    labels[i] = -1
                    exit_prices[i] = sl_target - slippage_cost
                    bars_to_exit[i] = bar_len
                    exit_reasons[i] = "sl"
                    pnl_r[i] = -1.0 - (total_friction / sl_d)
                    hit = True
                    break

                elif tp_hit:
                    labels[i] = 1
                    exit_prices[i] = tp_target - slippage_cost
                    bars_to_exit[i] = bar_len
                    exit_reasons[i] = "tp"
                    pnl_r[i] = (tp_d - total_friction) / sl_d
                    hit = True
                    break

            if not hit:
                # Vertical barrier (timeout) hit!
                exit_bar = min(n - 1, i + timeout)
                final_close = closes[exit_bar]
                labels[i] = 0
                exit_prices[i] = final_close
                bars_to_exit[i] = exit_bar - i
                exit_reasons[i] = "timeout"
                raw_diff = final_close - entry - total_friction
                pnl_r[i] = raw_diff / sl_d

        # The last timeout_bars cannot be fully evaluated without future data
        if timeout > 0:
            tail_len = min(n, timeout)
            if tail_len > 0:
                labels[-tail_len:] = 0
                exit_reasons[-tail_len:] = ["incomplete"] * tail_len

        out_df = pd.DataFrame(
            {
                "label": labels,
                "pnl_r": pnl_r,
                "exit_price": exit_prices,
                "bars_to_exit": bars_to_exit,
                "exit_reason": exit_reasons,
            },
            index=df.index,
        )

        # Class balance computation (ignoring incomplete edge bars)
        eval_mask = np.array([r != "incomplete" and r != "nan" for r in exit_reasons])
        eval_labels = labels[eval_mask]
        unique, counts = np.unique(eval_labels, return_counts=True)
        distribution = {str(k): int(v) for k, v in zip(unique, counts)}
        total = sum(distribution.values()) or 1
        class_balance = {k: round(v / total, 4) for k, v in distribution.items()}

        summary = (
            f"Triple Barrier labeled {total} bars. "
            f"TP (1): {distribution.get('1', 0)}, "
            f"SL (-1): {distribution.get('-1', 0)}, "
            f"Timeout (0): {distribution.get('0', 0)}"
        )
        log_bus.log("label_engine", summary, row_count=total, distribution=distribution)

        return LabelResult(
            df=out_df,
            distribution=distribution,
            class_balance=class_balance,
            summary=summary,
        )
