"""
Order Execution Simulator and Trade Data Record.
Simulates realistic trade fills:
- Bid/Ask spread
- Slippage on entry and exit
- Broker commission per lot
- Lot sizing based on fixed capital or % risk per trade
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class TradeRecord:
    trade_id: int
    entry_time: str
    exit_time: str
    direction: str       # "long" or "short"
    entry_price: float
    exit_price: float
    lot_size: float
    pnl_gross: float
    pnl_net: float
    pnl_r: float
    commission: float
    slippage_cost: float
    spread_cost: float
    exit_reason: str     # "tp", "sl", "timeout", "signal"
    bars_held: int


class OrderExecutionSimulator:
    """Calculates entry/exit fills, transaction costs, and position sizing."""

    def __init__(
        self,
        spread_pips: float = 2.0,
        slippage_pips: float = 0.5,
        commission_per_lot: float = 7.0,
        pip_value: float = 0.1,         # $0.10 per pip for 0.01 lot of Gold (1 oz) or $10/pip for 1.0 lot (100 oz)
        contract_size: float = 100.0,
        point_size: float = 0.01,
    ):
        self.spread_pips = spread_pips
        self.slippage_pips = slippage_pips
        self.commission_per_lot = commission_per_lot
        self.pip_value = pip_value
        self.contract_size = contract_size
        self.point_size = point_size

    def calculate_lot_size(
        self,
        capital: float,
        risk_pct: float,
        sl_distance_price: float,
        min_lot: float = 0.01,
        max_lot: float = 100.0,
        lot_step: float = 0.01,
    ) -> float:
        """Calculate position lot size based on capital risk percentage and SL distance."""
        risk_amount = capital * (risk_pct / 100.0)
        # For XAUUSD: 1 lot = 100 oz. A $1 price move on 1 lot = $100.
        # Loss for lot L with price diff d = L * contract_size * d.
        if sl_distance_price <= 0:
            return min_lot

        raw_lot = risk_amount / (sl_distance_price * self.contract_size)
        # Snap to lot_step
        stepped_lot = round(round(raw_lot / lot_step) * lot_step, 2)
        return max(min_lot, min(stepped_lot, max_lot))

    def calculate_fill_prices(
        self,
        raw_entry_price: float,
        raw_exit_price: float,
        direction: str = "long",
    ) -> tuple[float, float, float, float]:
        """
        Adjust raw price for spread and slippage.
        Returns: (fill_entry, fill_exit, spread_cost_per_unit, slippage_cost_per_unit)
        """
        pip_price = self.pip_value  # e.g., $0.10 price move per pip on gold
        spread_price = self.spread_pips * pip_price
        slip_price = self.slippage_pips * pip_price

        if direction.lower() == "long":
            # Buy at Ask: entry price + spread
            fill_entry = raw_entry_price + spread_price + slip_price
            # Sell at Bid: exit price - slippage
            fill_exit = raw_exit_price - slip_price
        else:
            # Short sell at Bid
            fill_entry = raw_entry_price - slip_price
            # Buy back at Ask
            fill_exit = raw_exit_price + spread_price + slip_price

        return fill_entry, fill_exit, spread_price, slip_price * 2
