"""
Data feed module — OHLCV data loading, validation, and resampling.

Supports CSV files, pandas DataFrames, and programmatic data generation
for backtesting trading strategies across multiple timeframes.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Iterator, Optional, Sequence


class Timeframe(Enum):
    """Supported chart timeframes."""
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    M30 = "30m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1D"
    W1 = "1W"
    MN = "1M"


@dataclass(frozen=True, slots=True)
class OHLCV:
    """Single OHLCV bar (candlestick)."""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    def __post_init__(self) -> None:
        if self.high < self.low:
            raise ValueError(
                f"High ({self.high}) must be >= Low ({self.low})"
            )
        if self.high < self.open or self.high < self.close:
            raise ValueError("High must be >= Open and Close")
        if self.low > self.open or self.low > self.close:
            raise ValueError("Low must be <= Open and Close")
        if self.volume < 0:
            raise ValueError("Volume must be non-negative")

    @property
    def is_bullish(self) -> bool:
        return self.close > self.open

    @property
    def is_bearish(self) -> bool:
        return self.close < self.open

    @property
    def body_size(self) -> float:
        return abs(self.close - self.open)

    @property
    def range_size(self) -> float:
        return self.high - self.low

    @property
    def upper_wick(self) -> float:
        return self.high - max(self.open, self.close)

    @property
    def lower_wick(self) -> float:
        return min(self.open, self.close) - self.low

    def __repr__(self) -> str:
        return f"OHLCV({self.timestamp.date()}, C={self.close})"


class DataFeed:
    """
    Manages OHLCV data for backtesting.

    Supports loading from CSV, pandas DataFrames, or raw bar lists.
    Provides iteration, slicing, and indicator-friendly accessors.
    """

    def __init__(
        self,
        bars: Sequence[OHLCV] | None = None,
        symbol: str = "UNKNOWN",
        timeframe: Timeframe = Timeframe.D1,
    ) -> None:
        self._bars: list[OHLCV] = list(bars) if bars else []
        self.symbol = symbol
        self.timeframe = timeframe
        self._validate_order()

    def _validate_order(self) -> None:
        """Ensure bars are in chronological order."""
        for i in range(1, len(self._bars)):
            if self._bars[i].timestamp <= self._bars[i - 1].timestamp:
                raise ValueError(
                    f"Bars must be in chronological order. "
                    f"Bar {i} ({self._bars[i].timestamp}) <= "
                    f"Bar {i-1} ({self._bars[i-1].timestamp})"
                )

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        symbol: str = "UNKNOWN",
        timeframe: Timeframe = Timeframe.D1,
        date_format: str = "%Y-%m-%d",
        has_header: bool = True,
    ) -> DataFeed:
        """
        Load OHLCV data from a CSV file.

        Expected columns: timestamp, open, high, low, close, volume
        """
        bars: list[OHLCV] = []
        path = Path(path)

        with path.open("r", newline="") as f:
            reader = csv.reader(f)
            if has_header:
                next(reader)  # skip header

            for row in reader:
                if len(row) < 5:
                    continue
                bar = OHLCV(
                    timestamp=datetime.strptime(row[0].strip(), date_format),
                    open=float(row[1]),
                    high=float(row[2]),
                    low=float(row[3]),
                    close=float(row[4]),
                    volume=float(row[5]) if len(row) > 5 else 0.0,
                )
                bars.append(bar)

        return cls(bars=bars, symbol=symbol, timeframe=timeframe)

    @classmethod
    def from_lists(
        cls,
        timestamps: Sequence[datetime],
        opens: Sequence[float],
        highs: Sequence[float],
        lows: Sequence[float],
        closes: Sequence[float],
        volumes: Sequence[float] | None = None,
        symbol: str = "UNKNOWN",
        timeframe: Timeframe = Timeframe.D1,
    ) -> DataFeed:
        """Build DataFeed from parallel lists (useful for programmatic data)."""
        n = len(timestamps)
        if not all(len(s) == n for s in [opens, highs, lows, closes]):
            raise ValueError("All price lists must have the same length")

        vols = volumes if volumes else [0.0] * n
        bars = [
            OHLCV(
                timestamp=timestamps[i],
                open=opens[i],
                high=highs[i],
                low=lows[i],
                close=closes[i],
                volume=vols[i],
            )
            for i in range(n)
        ]
        return cls(bars=bars, symbol=symbol, timeframe=timeframe)

    def add_bar(self, bar: OHLCV) -> None:
        """Append a new bar (must be chronologically after the last)."""
        if self._bars and bar.timestamp <= self._bars[-1].timestamp:
            raise ValueError("New bar must be after the last bar")
        self._bars.append(bar)

    @property
    def closes(self) -> list[float]:
        return [b.close for b in self._bars]

    @property
    def opens(self) -> list[float]:
        return [b.open for b in self._bars]

    @property
    def highs(self) -> list[float]:
        return [b.high for b in self._bars]

    @property
    def lows(self) -> list[float]:
        return [b.low for b in self._bars]

    @property
    def volumes(self) -> list[float]:
        return [b.volume for b in self._bars]

    @property
    def timestamps(self) -> list[datetime]:
        return [b.timestamp for b in self._bars]

    def __len__(self) -> int:
        return len(self._bars)

    def __getitem__(self, idx: int | slice) -> OHLCV | list[OHLCV]:
        return self._bars[idx]

    def __iter__(self) -> Iterator[OHLCV]:
        return iter(self._bars)

    def slice(self, start: int, end: int) -> DataFeed:
        """Return a new DataFeed with bars[start:end]."""
        return DataFeed(
            bars=self._bars[start:end],
            symbol=self.symbol,
            timeframe=self.timeframe,
        )

    def __repr__(self) -> str:
        return (
            f"DataFeed(symbol={self.symbol!r}, "
            f"timeframe={self.timeframe.value}, "
            f"bars={len(self._bars)})"
        )
