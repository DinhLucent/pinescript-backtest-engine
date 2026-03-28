"""
Portfolio module — Position tracking, PnL calculation, and order execution.

Simulates a brokerage account with realistic commission, slippage,
and margin tracking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Optional


class PositionSide(Enum):
    """Position direction."""
    LONG = auto()
    SHORT = auto()


@dataclass
class Position:
    """An open or closed trading position."""
    entry_time: datetime
    entry_price: float
    qty: float
    side: PositionSide
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    commission: float = 0.0
    slippage: float = 0.0

    @property
    def is_open(self) -> bool:
        return self.exit_time is None

    @property
    def pnl(self) -> float:
        """Realized or unrealized P&L."""
        if self.exit_price is None:
            return 0.0
        if self.side == PositionSide.LONG:
            raw = (self.exit_price - self.entry_price) * self.qty
        else:
            raw = (self.entry_price - self.exit_price) * self.qty
        return raw - self.commission - self.slippage

    @property
    def pnl_pct(self) -> float:
        """P&L as percentage of entry cost."""
        cost = self.entry_price * self.qty
        if cost == 0:
            return 0.0
        return (self.pnl / cost) * 100.0

    @property
    def duration(self) -> Optional[float]:
        """Duration in days (None if still open)."""
        if self.exit_time is None:
            return None
        delta = self.exit_time - self.entry_time
        return delta.total_seconds() / 86400.0

    def __repr__(self) -> str:
        status = "OPEN" if self.is_open else f"CLOSED({self.pnl_pct:+.2f}%)"
        return f"Position({self.side.name}, {status})"


class Portfolio:
    """
    Tracks account balance, positions, and trade history.

    Simulates order execution with commission and slippage.
    """

    def __init__(
        self,
        initial_capital: float = 10_000.0,
        commission_pct: float = 0.1,
        slippage_pct: float = 0.05,
    ) -> None:
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct
        self._cash = initial_capital
        self._open_positions: list[Position] = []
        self._closed_positions: list[Position] = []
        self._equity_curve: list[tuple[datetime, float]] = []

    @property
    def cash(self) -> float:
        return self._cash

    @property
    def open_positions(self) -> list[Position]:
        return list(self._open_positions)

    @property
    def closed_positions(self) -> list[Position]:
        return list(self._closed_positions)

    @property
    def total_trades(self) -> int:
        return len(self._closed_positions)

    @property
    def equity_curve(self) -> list[tuple[datetime, float]]:
        return list(self._equity_curve)

    def _calc_commission(self, price: float, qty: float) -> float:
        return price * qty * (self.commission_pct / 100.0)

    def _calc_slippage(self, price: float, qty: float) -> float:
        return price * qty * (self.slippage_pct / 100.0)

    def open_position(
        self,
        timestamp: datetime,
        price: float,
        qty: float,
        side: PositionSide,
    ) -> Position:
        """Open a new position with commission and slippage."""
        commission = self._calc_commission(price, qty)
        slippage = self._calc_slippage(price, qty)

        # Adjust entry price for slippage
        if side == PositionSide.LONG:
            fill_price = price * (1.0 + self.slippage_pct / 100.0)
        else:
            fill_price = price * (1.0 - self.slippage_pct / 100.0)

        cost = fill_price * qty + commission
        if cost > self._cash:
            raise ValueError(
                f"Insufficient capital. Required: {cost:.2f}, Available: {self._cash:.2f}"
            )

        self._cash -= cost

        pos = Position(
            entry_time=timestamp,
            entry_price=fill_price,
            qty=qty,
            side=side,
            commission=commission,
            slippage=slippage,
        )
        self._open_positions.append(pos)
        return pos

    def close_position(
        self,
        position: Position,
        timestamp: datetime,
        price: float,
    ) -> float:
        """Close a position and return realized PnL."""
        if position not in self._open_positions:
            raise ValueError("Position not found in open positions")

        commission = self._calc_commission(price, position.qty)

        # Adjust exit price for slippage
        if position.side == PositionSide.LONG:
            fill_price = price * (1.0 - self.slippage_pct / 100.0)
        else:
            fill_price = price * (1.0 + self.slippage_pct / 100.0)

        position.exit_time = timestamp
        position.exit_price = fill_price
        position.commission += commission

        # Return proceeds to cash
        if position.side == PositionSide.LONG:
            proceeds = fill_price * position.qty - commission
        else:
            # Short: profit = (entry - exit) * qty
            profit = (position.entry_price - fill_price) * position.qty
            proceeds = position.entry_price * position.qty + profit - commission

        self._cash += proceeds

        self._open_positions.remove(position)
        self._closed_positions.append(position)
        return position.pnl

    def close_all(self, timestamp: datetime, price: float) -> float:
        """Close all open positions. Returns total PnL."""
        total_pnl = 0.0
        for pos in list(self._open_positions):
            total_pnl += self.close_position(pos, timestamp, price)
        return total_pnl

    def get_equity(self, current_price: float) -> float:
        """Total equity = cash + mark-to-market value of open positions."""
        equity = self._cash
        for pos in self._open_positions:
            if pos.side == PositionSide.LONG:
                equity += current_price * pos.qty
            else:
                unrealized = (pos.entry_price - current_price) * pos.qty
                equity += pos.entry_price * pos.qty + unrealized
        return equity

    def record_equity(self, timestamp: datetime, price: float) -> None:
        """Snapshot equity at a point in time."""
        equity = self.get_equity(price)
        self._equity_curve.append((timestamp, equity))

    def has_open_long(self) -> bool:
        return any(p.side == PositionSide.LONG for p in self._open_positions)

    def has_open_short(self) -> bool:
        return any(p.side == PositionSide.SHORT for p in self._open_positions)

    def __repr__(self) -> str:
        return (
            f"Portfolio(cash={self._cash:.2f}, "
            f"open={len(self._open_positions)}, "
            f"closed={len(self._closed_positions)})"
        )
