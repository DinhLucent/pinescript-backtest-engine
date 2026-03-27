"""
Technical indicators module — PineScript v5 compatible implementations.

All indicators operate on plain Python lists for zero external dependencies.
Each function returns a list of the same length as the input, with None
for bars where the indicator is not yet ready (warmup period).
"""

from __future__ import annotations

from typing import Optional


def sma(source: list[float], length: int) -> list[Optional[float]]:
    """Simple Moving Average — ta.sma(source, length)."""
    if length < 1:
        raise ValueError("SMA length must be >= 1")
    n = len(source)
    result: list[Optional[float]] = [None] * n
    if n < length:
        return result

    window_sum = sum(source[:length])
    result[length - 1] = window_sum / length

    for i in range(length, n):
        window_sum += source[i] - source[i - length]
        result[i] = window_sum / length

    return result


def ema(source: list[float], length: int) -> list[Optional[float]]:
    """Exponential Moving Average — ta.ema(source, length)."""
    if length < 1:
        raise ValueError("EMA length must be >= 1")
    n = len(source)
    result: list[Optional[float]] = [None] * n
    if n < length:
        return result

    # Seed with SMA
    seed = sum(source[:length]) / length
    result[length - 1] = seed
    multiplier = 2.0 / (length + 1)

    for i in range(length, n):
        prev = result[i - 1]
        if prev is None:
            continue
        result[i] = (source[i] - prev) * multiplier + prev

    return result


def rsi(source: list[float], length: int = 14) -> list[Optional[float]]:
    """
    Relative Strength Index — ta.rsi(source, length).

    Uses Wilder's smoothing (exponential moving average of gains/losses).
    """
    if length < 1:
        raise ValueError("RSI length must be >= 1")
    n = len(source)
    result: list[Optional[float]] = [None] * n
    if n < length + 1:
        return result

    # Calculate price changes
    changes = [source[i] - source[i - 1] for i in range(1, n)]
    gains = [max(c, 0.0) for c in changes]
    losses = [abs(min(c, 0.0)) for c in changes]

    # First average
    avg_gain = sum(gains[:length]) / length
    avg_loss = sum(losses[:length]) / length

    if avg_loss == 0:
        result[length] = 100.0
    else:
        rs = avg_gain / avg_loss
        result[length] = 100.0 - (100.0 / (1.0 + rs))

    # Wilder's smoothing
    for i in range(length, len(changes)):
        avg_gain = (avg_gain * (length - 1) + gains[i]) / length
        avg_loss = (avg_loss * (length - 1) + losses[i]) / length

        if avg_loss == 0:
            result[i + 1] = 100.0
        else:
            rs = avg_gain / avg_loss
            result[i + 1] = 100.0 - (100.0 / (1.0 + rs))

    return result


def macd(
    source: list[float],
    fast_length: int = 12,
    slow_length: int = 26,
    signal_length: int = 9,
) -> tuple[list[Optional[float]], list[Optional[float]], list[Optional[float]]]:
    """
    MACD — ta.macd(source, fast, slow, signal).

    Returns: (macd_line, signal_line, histogram)
    """
    fast_ema = ema(source, fast_length)
    slow_ema = ema(source, slow_length)
    n = len(source)

    macd_line: list[Optional[float]] = [None] * n
    for i in range(n):
        if fast_ema[i] is not None and slow_ema[i] is not None:
            macd_line[i] = fast_ema[i] - slow_ema[i]

    # Signal line = EMA of MACD line (skip None values)
    macd_values = [v for v in macd_line if v is not None]
    if len(macd_values) < signal_length:
        return macd_line, [None] * n, [None] * n

    signal_ema = ema(macd_values, signal_length)

    signal_line: list[Optional[float]] = [None] * n
    histogram: list[Optional[float]] = [None] * n

    macd_idx = 0
    for i in range(n):
        if macd_line[i] is not None:
            if macd_idx < len(signal_ema) and signal_ema[macd_idx] is not None:
                signal_line[i] = signal_ema[macd_idx]
                histogram[i] = macd_line[i] - signal_ema[macd_idx]
            macd_idx += 1

    return macd_line, signal_line, histogram


def bollinger_bands(
    source: list[float],
    length: int = 20,
    mult: float = 2.0,
) -> tuple[list[Optional[float]], list[Optional[float]], list[Optional[float]]]:
    """
    Bollinger Bands — ta.bb(source, length, mult).

    Returns: (upper, middle, lower)
    """
    middle = sma(source, length)
    n = len(source)
    upper: list[Optional[float]] = [None] * n
    lower: list[Optional[float]] = [None] * n

    for i in range(length - 1, n):
        mid = middle[i]
        if mid is None:
            continue
        # Standard deviation
        window = source[i - length + 1 : i + 1]
        mean = sum(window) / length
        variance = sum((x - mean) ** 2 for x in window) / length
        std_dev = variance ** 0.5

        upper[i] = mid + mult * std_dev
        lower[i] = mid - mult * std_dev

    return upper, middle, lower


def atr(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    length: int = 14,
) -> list[Optional[float]]:
    """
    Average True Range — ta.atr(length).

    Uses Wilder's smoothing.
    """
    if length < 1:
        raise ValueError("ATR length must be >= 1")
    n = len(highs)
    if n != len(lows) or n != len(closes):
        raise ValueError("Price lists must have equal length")

    result: list[Optional[float]] = [None] * n
    if n < 2:
        return result

    # True ranges
    tr_values: list[float] = [highs[0] - lows[0]]
    for i in range(1, n):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        tr_values.append(tr)

    if n < length:
        return result

    # First ATR = simple average
    first_atr = sum(tr_values[:length]) / length
    result[length - 1] = first_atr

    # Wilder's smoothing
    prev_atr = first_atr
    for i in range(length, n):
        current_atr = (prev_atr * (length - 1) + tr_values[i]) / length
        result[i] = current_atr
        prev_atr = current_atr

    return result


def stochastic(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    k_length: int = 14,
    k_smooth: int = 1,
    d_smooth: int = 3,
) -> tuple[list[Optional[float]], list[Optional[float]]]:
    """
    Stochastic Oscillator — ta.stoch(close, high, low, length).

    Returns: (%K, %D)
    """
    n = len(closes)
    raw_k: list[Optional[float]] = [None] * n

    for i in range(k_length - 1, n):
        window_high = max(highs[i - k_length + 1 : i + 1])
        window_low = min(lows[i - k_length + 1 : i + 1])
        denom = window_high - window_low
        if denom == 0:
            raw_k[i] = 50.0
        else:
            raw_k[i] = ((closes[i] - window_low) / denom) * 100.0

    # Smooth %K
    k_values = [v if v is not None else 0.0 for v in raw_k]
    smoothed_k = sma(k_values, k_smooth) if k_smooth > 1 else raw_k

    # %D = SMA of %K
    d_values = [v if v is not None else 0.0 for v in smoothed_k]
    pct_d = sma(d_values, d_smooth)

    return smoothed_k, pct_d


def crossover(
    series_a: list[Optional[float]],
    series_b: list[Optional[float]],
) -> list[bool]:
    """
    Crossover detection — ta.crossover(a, b).

    Returns True when series_a crosses above series_b.
    """
    n = min(len(series_a), len(series_b))
    result = [False] * n
    for i in range(1, n):
        a_prev, a_curr = series_a[i - 1], series_a[i]
        b_prev, b_curr = series_b[i - 1], series_b[i]
        if all(v is not None for v in [a_prev, a_curr, b_prev, b_curr]):
            result[i] = a_prev <= b_prev and a_curr > b_curr
    return result


def crossunder(
    series_a: list[Optional[float]],
    series_b: list[Optional[float]],
) -> list[bool]:
    """
    Crossunder detection — ta.crossunder(a, b).

    Returns True when series_a crosses below series_b.
    """
    n = min(len(series_a), len(series_b))
    result = [False] * n
    for i in range(1, n):
        a_prev, a_curr = series_a[i - 1], series_a[i]
        b_prev, b_curr = series_b[i - 1], series_b[i]
        if all(v is not None for v in [a_prev, a_curr, b_prev, b_curr]):
            result[i] = a_prev >= b_prev and a_curr < b_curr
    return result
