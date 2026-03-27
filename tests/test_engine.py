"""
Tests for the pinescript-backtest-engine.

Covers: OHLCV validation, DataFeed loading, technical indicators,
strategy signals, portfolio management, engine execution, and metrics.
"""

import math
from datetime import datetime, timedelta

import pytest

from pinescript_backtest.data_feed import OHLCV, DataFeed, Timeframe
from pinescript_backtest.engine import BacktestEngine
from pinescript_backtest.indicators import (
    atr,
    bollinger_bands,
    crossover,
    crossunder,
    ema,
    macd,
    rsi,
    sma,
    stochastic,
)
from pinescript_backtest.metrics import PerformanceMetrics
from pinescript_backtest.portfolio import Portfolio, Position, PositionSide
from pinescript_backtest.strategy import Signal, SignalType, Strategy


# ──────────────────────── Helpers ────────────────────────


def make_bars(prices: list[float], start: datetime | None = None) -> list[OHLCV]:
    """Generate OHLCV bars from close prices."""
    base = start or datetime(2024, 1, 1)
    bars = []
    for i, price in enumerate(prices):
        bars.append(
            OHLCV(
                timestamp=base + timedelta(days=i),
                open=price * 0.99,
                high=price * 1.02,
                low=price * 0.97,
                close=price,
                volume=1000.0,
            )
        )
    return bars


def make_data(prices: list[float]) -> DataFeed:
    """Quick DataFeed from close prices."""
    return DataFeed(bars=make_bars(prices), symbol="TEST", timeframe=Timeframe.D1)


# ──────────────────────── OHLCV Tests ────────────────────────


class TestOHLCV:
    def test_basic_bar(self):
        bar = OHLCV(
            timestamp=datetime(2024, 1, 1),
            open=100.0, high=105.0, low=95.0, close=102.0, volume=500.0,
        )
        assert bar.is_bullish
        assert not bar.is_bearish
        assert bar.body_size == 2.0
        assert bar.range_size == 10.0

    def test_bearish_bar(self):
        bar = OHLCV(
            timestamp=datetime(2024, 1, 1),
            open=105.0, high=107.0, low=98.0, close=100.0,
        )
        assert bar.is_bearish
        assert not bar.is_bullish

    def test_invalid_high_low(self):
        with pytest.raises(ValueError, match="High.*must be >= Low"):
            OHLCV(
                timestamp=datetime(2024, 1, 1),
                open=100.0, high=95.0, low=105.0, close=100.0,
            )

    def test_negative_volume(self):
        with pytest.raises(ValueError, match="Volume"):
            OHLCV(
                timestamp=datetime(2024, 1, 1),
                open=100.0, high=105.0, low=95.0, close=100.0,
                volume=-10.0,
            )

    def test_wicks(self):
        bar = OHLCV(
            timestamp=datetime(2024, 1, 1),
            open=100.0, high=110.0, low=90.0, close=105.0,
        )
        assert bar.upper_wick == 5.0   # 110 - 105
        assert bar.lower_wick == 10.0  # 100 - 90


# ──────────────────────── DataFeed Tests ────────────────────────


class TestDataFeed:
    def test_from_bars(self):
        data = make_data([100, 101, 102, 103])
        assert len(data) == 4
        assert data.symbol == "TEST"
        assert data.closes == [100, 101, 102, 103]

    def test_chronological_order(self):
        bars = make_bars([100, 101])
        bars[0], bars[1] = bars[1], bars[0]  # swap → wrong order
        with pytest.raises(ValueError, match="chronological"):
            DataFeed(bars=bars)

    def test_slice(self):
        data = make_data([100, 101, 102, 103, 104])
        sliced = data.slice(1, 3)
        assert len(sliced) == 2
        assert sliced.closes == [101, 102]

    def test_iteration(self):
        data = make_data([100, 101, 102])
        closes = [bar.close for bar in data]
        assert closes == [100, 101, 102]


# ──────────────────────── Indicator Tests ────────────────────────


class TestIndicators:
    def test_sma(self):
        result = sma([1, 2, 3, 4, 5], 3)
        assert result[0] is None
        assert result[1] is None
        assert result[2] == pytest.approx(2.0)
        assert result[3] == pytest.approx(3.0)
        assert result[4] == pytest.approx(4.0)

    def test_sma_invalid_length(self):
        with pytest.raises(ValueError):
            sma([1, 2, 3], 0)

    def test_ema(self):
        result = ema([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 3)
        assert result[0] is None
        assert result[1] is None
        assert result[2] == pytest.approx(2.0)  # seed = SMA(1,2,3) = 2.0
        assert result[3] is not None
        # EMA should be closer to recent values
        assert result[-1] > result[2]

    def test_rsi_range(self):
        """RSI should be between 0 and 100."""
        prices = [44, 44.34, 44.09, 43.61, 44.33, 44.83, 45.10,
                  45.42, 45.84, 46.08, 45.89, 46.03, 45.61, 46.28,
                  46.28, 46.00, 46.03, 46.41, 46.22, 45.64]
        result = rsi(prices, 14)
        for val in result:
            if val is not None:
                assert 0 <= val <= 100

    def test_macd(self):
        prices = list(range(1, 50))
        macd_line, signal_line, hist = macd(prices)
        assert len(macd_line) == len(prices)
        # MACD values should exist after slow period
        non_none = [v for v in macd_line if v is not None]
        assert len(non_none) > 0

    def test_bollinger_bands(self):
        prices = [10.0 + i * 0.5 for i in range(30)]
        upper, middle, lower = bollinger_bands(prices, 20, 2.0)
        for i in range(20, 30):
            assert upper[i] > middle[i] > lower[i]

    def test_atr(self):
        n = 20
        highs = [100 + i for i in range(n)]
        lows = [95 + i for i in range(n)]
        closes = [98 + i for i in range(n)]
        result = atr(highs, lows, closes, 14)
        assert result[13] is not None
        assert result[13] > 0

    def test_crossover(self):
        a = [1, 2, 3, 4, 5]
        b = [5, 4, 3, 2, 1]
        result = crossover(a, b)
        # a crosses above b somewhere in the middle
        assert any(result)

    def test_crossunder(self):
        a = [5, 4, 3, 2, 1]
        b = [1, 2, 3, 4, 5]
        result = crossunder(a, b)
        assert any(result)

    def test_stochastic(self):
        highs = [10 + i for i in range(20)]
        lows = [5 + i for i in range(20)]
        closes = [8 + i for i in range(20)]
        k, d = stochastic(highs, lows, closes, 14)
        for val in k:
            if val is not None:
                assert 0 <= val <= 100


# ──────────────────────── Portfolio Tests ────────────────────────


class TestPortfolio:
    def test_open_close_position(self):
        pf = Portfolio(initial_capital=10000, commission_pct=0.0, slippage_pct=0.0)
        ts = datetime(2024, 1, 1)
        pos = pf.open_position(ts, 100.0, 10.0, PositionSide.LONG)
        assert pos.is_open
        assert pf.cash == pytest.approx(9000.0)

        pf.close_position(pos, ts + timedelta(days=1), 110.0)
        assert not pos.is_open
        assert pos.pnl == pytest.approx(100.0)  # (110-100)*10

    def test_insufficient_capital(self):
        pf = Portfolio(initial_capital=100, commission_pct=0.0, slippage_pct=0.0)
        ts = datetime(2024, 1, 1)
        with pytest.raises(ValueError, match="Insufficient"):
            pf.open_position(ts, 200.0, 10.0, PositionSide.LONG)

    def test_equity_tracking(self):
        pf = Portfolio(initial_capital=10000, commission_pct=0.0, slippage_pct=0.0)
        ts = datetime(2024, 1, 1)
        pf.open_position(ts, 100.0, 10.0, PositionSide.LONG)
        equity = pf.get_equity(110.0)
        assert equity == pytest.approx(10100.0)  # 9000 cash + 10*110


# ──────────────────────── Strategy Tests ────────────────────────


class SimpleSMAStrategy(Strategy):
    """Test strategy: buy when price > SMA(5), sell when below."""

    def __init__(self):
        super().__init__(name="SMA Crossover", initial_capital=10000.0)
        self.sma_length = 5

    def on_bar(self, bar_index: int, data: DataFeed) -> None:
        if bar_index < self.sma_length:
            return

        closes = data.closes
        sma_vals = sma(closes[: bar_index + 1], self.sma_length)
        current_sma = sma_vals[-1]

        if current_sma is None:
            return

        price = data[bar_index].close

        from pinescript_backtest.portfolio import PositionSide

        if price > current_sma:
            self.entry(SignalType.LONG, comment="SMA breakout")
        elif price < current_sma:
            self.close(SignalType.EXIT_ALL, comment="Below SMA")


class TestStrategy:
    def test_signal_emission(self):
        strategy = SimpleSMAStrategy()
        data = make_data([100, 102, 104, 106, 108, 110, 105, 100])
        strategy._data = data

        strategy._current_bar = 5
        strategy.on_bar(5, data)
        assert len(strategy.signals) > 0

    def test_strategy_reset(self):
        strategy = SimpleSMAStrategy()
        data = make_data([100, 102, 104])
        strategy._data = data
        strategy._current_bar = 2
        strategy.emit_signal(SignalType.LONG)
        assert len(strategy.signals) == 1
        strategy.reset()
        assert len(strategy.signals) == 0


# ──────────────────────── Engine Tests ────────────────────────


class TestEngine:
    def test_full_backtest(self):
        """Run a complete backtest and verify metrics."""
        # Trending market: prices go up then down
        prices = [100 + i * 2 for i in range(20)] + [140 - i * 2 for i in range(20)]
        data = make_data(prices)
        strategy = SimpleSMAStrategy()
        engine = BacktestEngine()

        result = engine.run(strategy, data)

        assert result.strategy_name == "SMA Crossover"
        assert result.metrics.total_trades > 0
        assert isinstance(result.metrics.sharpe_ratio, float)
        assert isinstance(result.metrics.max_drawdown, float)

    def test_empty_data(self):
        """Engine should handle empty data gracefully."""
        data = DataFeed(bars=[], symbol="EMPTY")
        strategy = SimpleSMAStrategy()
        engine = BacktestEngine()
        result = engine.run(strategy, data)
        assert result.metrics.total_trades == 0


# ──────────────────────── Metrics Tests ────────────────────────


class TestMetrics:
    def test_empty_portfolio(self):
        pf = Portfolio(initial_capital=10000)
        metrics = PerformanceMetrics.calculate(pf)
        assert metrics.total_trades == 0
        assert metrics.total_return == 0.0

    def test_winning_portfolio(self):
        pf = Portfolio(initial_capital=10000, commission_pct=0.0, slippage_pct=0.0)
        ts = datetime(2024, 1, 1)

        # Three winning trades
        for i in range(3):
            pos = pf.open_position(ts + timedelta(days=i*2), 100.0, 10.0, PositionSide.LONG)
            pf.record_equity(ts + timedelta(days=i*2), 100.0)
            pf.close_position(pos, ts + timedelta(days=i*2+1), 110.0)
            pf.record_equity(ts + timedelta(days=i*2+1), 110.0)

        metrics = PerformanceMetrics.calculate(pf)
        assert metrics.total_trades == 3
        assert metrics.winning_trades == 3
        assert metrics.win_rate == 100.0
        assert metrics.total_return > 0

    def test_summary_output(self):
        pf = Portfolio(initial_capital=10000, commission_pct=0.0, slippage_pct=0.0)
        ts = datetime(2024, 1, 1)
        pos = pf.open_position(ts, 100.0, 10.0, PositionSide.LONG)
        pf.record_equity(ts, 100.0)
        pf.close_position(pos, ts + timedelta(days=1), 105.0)
        pf.record_equity(ts + timedelta(days=1), 105.0)

        metrics = PerformanceMetrics.calculate(pf)
        summary = metrics.summary()
        assert "BACKTEST PERFORMANCE REPORT" in summary
        assert "Win Rate" in summary
        assert "Sharpe" in summary
