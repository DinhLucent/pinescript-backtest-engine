"""
PineScript Backtest Engine — Advanced backtesting framework for trading strategies.

Supports strategy parsing, multi-timeframe OHLCV data, risk metrics,
position sizing, and comprehensive performance reporting.
"""

__version__ = "0.1.0"
__author__ = "DinhLucent"

from pinescript_backtest.engine import BacktestEngine
from pinescript_backtest.strategy import Strategy, Signal, SignalType
from pinescript_backtest.portfolio import Portfolio, Position, PositionSide
from pinescript_backtest.data_feed import DataFeed, OHLCV, Timeframe
from pinescript_backtest.metrics import PerformanceMetrics

__all__ = [
    "BacktestEngine",
    "Strategy",
    "Signal",
    "SignalType",
    "Portfolio",
    "Position",
    "PositionSide",
    "DataFeed",
    "OHLCV",
    "Timeframe",
    "PerformanceMetrics",
]
