"""
Strategy module — Define and compose trading strategies.

Strategies emit signals (LONG, SHORT, EXIT) based on indicator logic.
Designed to mirror PineScript v5 strategy() semantics.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Optional

from pinescript_backtest.data_feed import DataFeed


class SignalType(Enum):
    """Trading signal type."""
    LONG = auto()
    SHORT = auto()
    EXIT_LONG = auto()
    EXIT_SHORT = auto()
    EXIT_ALL = auto()


@dataclass(frozen=True, slots=True)
class Signal:
    """A trading signal emitted by a strategy."""
    bar_index: int
    timestamp: datetime
    signal_type: SignalType
    price: float
    qty: float = 1.0
    comment: str = ""
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None


class Strategy(ABC):
    """
    Base class for all trading strategies.

    Subclass and implement `on_bar()` to define your trading logic.
    Use `emit_signal()` to generate trading signals.

    Mirrors PineScript v5:
        strategy.entry("Long", strategy.long)
        strategy.close("Long")
    """

    def __init__(
        self,
        name: str = "Unnamed Strategy",
        initial_capital: float = 10_000.0,
        commission_pct: float = 0.1,
        slippage_pct: float = 0.05,
        pyramiding: int = 1,
        default_qty: float = 1.0,
        stop_loss_pct: Optional[float] = None,
        take_profit_pct: Optional[float] = None,
    ) -> None:
        self.name = name
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct
        self.pyramiding = pyramiding
        self.default_qty = default_qty
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self._signals: list[Signal] = []
        self._data: Optional[DataFeed] = None
        self._current_bar: int = 0

    @abstractmethod
    def on_bar(self, bar_index: int, data: DataFeed) -> None:
        """
        Called for each bar during the backtest.

        Access historical data via data[bar_index], indicators, etc.
        Emit signals using self.emit_signal().
        """
        ...

    def on_init(self, data: DataFeed) -> None:
        """Called once before the backtest starts. Override for setup."""
        pass

    def emit_signal(
        self,
        signal_type: SignalType,
        price: Optional[float] = None,
        qty: Optional[float] = None,
        comment: str = "",
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
    ) -> Signal:
        """Emit a trading signal at the current bar."""
        if self._data is None:
            raise RuntimeError("Strategy not bound to data feed")

        bar = self._data[self._current_bar]
        signal = Signal(
            bar_index=self._current_bar,
            timestamp=bar.timestamp,
            signal_type=signal_type,
            price=price if price is not None else bar.close,
            qty=qty if qty is not None else self.default_qty,
            comment=comment,
            stop_loss=stop_loss,
            take_profit=take_profit,
        )
        self._signals.append(signal)
        return signal

    def entry(
        self,
        direction: SignalType,
        qty: Optional[float] = None,
        comment: str = "",
        stop: Optional[float] = None,
        limit: Optional[float] = None,
    ) -> Signal:
        """Convenience method — mirrors strategy.entry()."""
        return self.emit_signal(
            signal_type=direction,
            qty=qty,
            comment=comment,
            stop_loss=stop,
            take_profit=limit,
        )

    def close(
        self,
        direction: SignalType = SignalType.EXIT_ALL,
        comment: str = "",
    ) -> Signal:
        """Convenience method — mirrors strategy.close()."""
        return self.emit_signal(signal_type=direction, comment=comment)

    @property
    def signals(self) -> list[Signal]:
        return list(self._signals)

    def reset(self) -> None:
        """Reset strategy state for a fresh run."""
        self._signals.clear()
        self._data = None
        self._current_bar = 0

    def __repr__(self) -> str:
        return f"Strategy({self.name!r}, capital={self.initial_capital})"
