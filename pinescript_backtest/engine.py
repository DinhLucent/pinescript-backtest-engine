"""
Backtest engine — Orchestrates strategy execution over historical data.

Drives the bar-by-bar simulation loop, processes signals,
manages the portfolio, and collects performance metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from pinescript_backtest.data_feed import DataFeed
from pinescript_backtest.metrics import PerformanceMetrics
from pinescript_backtest.portfolio import Portfolio, PositionSide
from pinescript_backtest.strategy import Signal, SignalType, Strategy


@dataclass
class BacktestResult:
    """Container for backtest results."""
    strategy_name: str
    symbol: str
    metrics: PerformanceMetrics
    signals: list[Signal]
    portfolio: Portfolio
    data: DataFeed


class BacktestEngine:
    """
    Main backtest engine — runs a strategy over a DataFeed.

    Usage:
        engine = BacktestEngine()
        result = engine.run(strategy, data)
        print(result.metrics.summary())
    """

    def __init__(
        self,
        risk_free_rate: float = 0.0,
        trading_days_per_year: int = 252,
    ) -> None:
        self.risk_free_rate = risk_free_rate
        self.trading_days_per_year = trading_days_per_year

    def run(
        self,
        strategy: Strategy,
        data: DataFeed,
        start_bar: int = 0,
        end_bar: Optional[int] = None,
    ) -> BacktestResult:
        """
        Execute a backtest.

        Args:
            strategy: Trading strategy instance.
            data: Historical OHLCV data.
            start_bar: First bar to process (default 0).
            end_bar: Last bar to process (default: all bars).

        Returns:
            BacktestResult with metrics, signals, and portfolio state.
        """
        strategy.reset()
        strategy._data = data

        portfolio = Portfolio(
            initial_capital=strategy.initial_capital,
            commission_pct=strategy.commission_pct,
            slippage_pct=strategy.slippage_pct,
        )

        # Initialize strategy
        strategy.on_init(data)

        end = end_bar if end_bar is not None else len(data)

        # Record initial equity
        if len(data) > 0:
            portfolio.record_equity(data[0].timestamp, data[0].close)

        # --- Bar-by-bar simulation ---
        for i in range(start_bar, end):
            bar = data[i]
            strategy._current_bar = i

            # Check stop-loss / take-profit on open positions
            self._automated_exit(portfolio, bar, strategy)

            # Get signals before this bar
            signals_before = len(strategy._signals)

            # Run strategy logic
            strategy.on_bar(i, data)

            # Process new signals
            new_signals = strategy._signals[signals_before:]
            for signal in new_signals:
                self._process_signal(signal, portfolio, strategy)

            # Record equity
            portfolio.record_equity(bar.timestamp, bar.close)

        # Close remaining positions at last bar
        if len(data) > 0:
            last_bar = data[end - 1]
            portfolio.close_all(last_bar.timestamp, last_bar.close)

        # Calculate metrics
        metrics = PerformanceMetrics.calculate(
            portfolio,
            risk_free_rate=self.risk_free_rate,
            trading_days_per_year=self.trading_days_per_year,
        )

        return BacktestResult(
            strategy_name=strategy.name,
            symbol=data.symbol,
            metrics=metrics,
            signals=strategy.signals,
            portfolio=portfolio,
            data=data,
        )

    def _process_signal(
        self,
        signal: Signal,
        portfolio: Portfolio,
        strategy: Strategy,
    ) -> None:
        """Convert a signal into portfolio actions."""
        if signal.signal_type == SignalType.LONG:
            # Check pyramiding
            long_count = sum(
                1 for p in portfolio.open_positions
                if p.side == PositionSide.LONG
            )
            if long_count >= strategy.pyramiding:
                return
            # Close any shorts first
            for pos in list(portfolio.open_positions):
                if pos.side == PositionSide.SHORT:
                    portfolio.close_position(
                        pos, signal.timestamp, signal.price
                    )
            try:
                portfolio.open_position(
                    timestamp=signal.timestamp,
                    price=signal.price,
                    qty=signal.qty,
                    side=PositionSide.LONG,
                )
            except ValueError:
                pass  # Insufficient capital

        elif signal.signal_type == SignalType.SHORT:
            short_count = sum(
                1 for p in portfolio.open_positions
                if p.side == PositionSide.SHORT
            )
            if short_count >= strategy.pyramiding:
                return
            # Close any longs first
            for pos in list(portfolio.open_positions):
                if pos.side == PositionSide.LONG:
                    portfolio.close_position(
                        pos, signal.timestamp, signal.price
                    )
            try:
                portfolio.open_position(
                    timestamp=signal.timestamp,
                    price=signal.price,
                    qty=signal.qty,
                    side=PositionSide.SHORT,
                )
            except ValueError:
                pass

        elif signal.signal_type == SignalType.EXIT_LONG:
            for pos in list(portfolio.open_positions):
                if pos.side == PositionSide.LONG:
                    portfolio.close_position(
                        pos, signal.timestamp, signal.price
                    )

        elif signal.signal_type == SignalType.EXIT_SHORT:
            for pos in list(portfolio.open_positions):
                if pos.side == PositionSide.SHORT:
                    portfolio.close_position(
                        pos, signal.timestamp, signal.price
                    )

        elif signal.signal_type == SignalType.EXIT_ALL:
            portfolio.close_all(signal.timestamp, signal.price)

    def _check_exit_conditions(
        self,
        portfolio: Portfolio,
        timestamp: datetime,
        bar: OHLCV,
    ) -> None:
        """Check stop-loss and take-profit on open positions."""
        for pos in list(portfolio.open_positions):
            # Check price levels
            # LONG: SL at entry * (1-sl_pct), TP at entry * (1+tp_pct)
            # Use intra-bar low for SL and intra-bar high for TP
            sl_price = None
            tp_price = None
            
            # Use global strategy settings if available
            # Note: In a real system, we'd pull sl/tp from the signal that opened the position
            # For this engine, we assume the provided strategy holds the thresholds
            
            # This is a bit of a hack since 'strategy' isn't passed here in the current signature
            # I will modify the caller to pass it.
            pass

    def _automated_exit(self, portfolio: Portfolio, bar: OHLCV, strategy: Strategy) -> None:
        for pos in list(portfolio.open_positions):
            triggered = False
            exit_price = None
            comment = ""

            sl_pct = strategy.stop_loss_pct
            tp_pct = strategy.take_profit_pct

            if pos.side == PositionSide.LONG:
                if sl_pct and bar.low <= pos.entry_price * (1 - sl_pct / 100.0):
                    triggered = True
                    exit_price = pos.entry_price * (1 - sl_pct / 100.0)
                    comment = "Stop Loss (Auto)"
                elif tp_pct and bar.high >= pos.entry_price * (1 + tp_pct / 100.0):
                    triggered = True
                    exit_price = pos.entry_price * (1 + tp_pct / 100.0)
                    comment = "Take Profit (Auto)"
            else: # SHORT
                if sl_pct and bar.high >= pos.entry_price * (1 + sl_pct / 100.0):
                    triggered = True
                    exit_price = pos.entry_price * (1 + sl_pct / 100.0)
                    comment = "Stop Loss (Auto)"
                elif tp_pct and bar.low <= pos.entry_price * (1 - tp_pct / 100.0):
                    triggered = True
                    exit_price = pos.entry_price * (1 - tp_pct / 100.0)
                    comment = "Take Profit (Auto)"

            if triggered:
                portfolio.close_position(pos, bar.timestamp, exit_price)
                # Emit a synthetic exit signal for transparency
                strategy.emit_signal(
                    SignalType.EXIT_ALL, 
                    price=exit_price, 
                    comment=comment
                )
