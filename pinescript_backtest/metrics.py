"""
Performance metrics module — Comprehensive risk and return analytics.

Calculates Sharpe ratio, Sortino ratio, max drawdown, win rate,
profit factor, expectancy, and more.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from pinescript_backtest.portfolio import Portfolio, Position, PositionSide


@dataclass
class DrawdownInfo:
    """Drawdown analysis result."""
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    max_drawdown_duration_days: float = 0.0
    current_drawdown: float = 0.0
    current_drawdown_pct: float = 0.0


@dataclass
class PerformanceMetrics:
    """
    Comprehensive backtest performance report.

    All metrics are calculated from closed trades and equity curve.
    """
    # --- Overview ---
    total_return: float = 0.0
    total_return_pct: float = 0.0
    annualized_return_pct: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    break_even_trades: int = 0

    # --- Profitability ---
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    largest_win: float = 0.0
    largest_loss: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0
    avg_trade_pnl: float = 0.0

    # --- Risk ---
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    avg_drawdown: float = 0.0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0

    # --- Duration ---
    avg_trade_duration_days: float = 0.0
    avg_winning_duration_days: float = 0.0
    avg_losing_duration_days: float = 0.0
    total_days_in_market: float = 0.0

    # --- Long/Short Split ---
    long_trades: int = 0
    short_trades: int = 0
    long_pnl: float = 0.0
    short_pnl: float = 0.0

    @classmethod
    def calculate(
        cls,
        portfolio: Portfolio,
        risk_free_rate: float = 0.0,
        trading_days_per_year: int = 252,
    ) -> PerformanceMetrics:
        """Calculate all metrics from a completed portfolio."""
        metrics = cls()
        trades = portfolio.closed_positions
        equity_curve = portfolio.equity_curve

        if not trades:
            return metrics

        # --- Basic counts ---
        metrics.total_trades = len(trades)
        pnls = [t.pnl for t in trades]
        metrics.total_return = sum(pnls)
        metrics.total_return_pct = (
            (metrics.total_return / portfolio.initial_capital) * 100.0
        )

        wins = [t for t in trades if t.pnl > 0]
        losses = [t for t in trades if t.pnl < 0]
        be = [t for t in trades if t.pnl == 0]

        metrics.winning_trades = len(wins)
        metrics.losing_trades = len(losses)
        metrics.break_even_trades = len(be)

        # --- Win rate ---
        metrics.win_rate = (
            len(wins) / len(trades) * 100.0 if trades else 0.0
        )

        # --- Averages ---
        metrics.avg_win = (
            sum(t.pnl for t in wins) / len(wins) if wins else 0.0
        )
        metrics.avg_loss = (
            sum(t.pnl for t in losses) / len(losses) if losses else 0.0
        )
        metrics.largest_win = max(pnls) if pnls else 0.0
        metrics.largest_loss = min(pnls) if pnls else 0.0
        metrics.avg_trade_pnl = sum(pnls) / len(pnls) if pnls else 0.0

        # --- Profit Factor ---
        gross_profit = sum(t.pnl for t in wins)
        gross_loss = abs(sum(t.pnl for t in losses))
        metrics.profit_factor = (
            gross_profit / gross_loss if gross_loss > 0 else float("inf")
        )

        # --- Expectancy ---
        if trades:
            win_pct = len(wins) / len(trades)
            loss_pct = len(losses) / len(trades)
            metrics.expectancy = (
                win_pct * metrics.avg_win + loss_pct * metrics.avg_loss
            )

        # --- Consecutive wins/losses ---
        metrics.max_consecutive_wins = _max_consecutive(pnls, positive=True)
        metrics.max_consecutive_losses = _max_consecutive(pnls, positive=False)

        # --- Long/Short split ---
        longs = [t for t in trades if t.side == PositionSide.LONG]
        shorts = [t for t in trades if t.side == PositionSide.SHORT]
        metrics.long_trades = len(longs)
        metrics.short_trades = len(shorts)
        metrics.long_pnl = sum(t.pnl for t in longs)
        metrics.short_pnl = sum(t.pnl for t in shorts)

        # --- Duration ---
        durations = [t.duration for t in trades if t.duration is not None]
        if durations:
            metrics.avg_trade_duration_days = sum(durations) / len(durations)
            metrics.total_days_in_market = sum(durations)

        win_durations = [
            t.duration for t in wins if t.duration is not None
        ]
        loss_durations = [
            t.duration for t in losses if t.duration is not None
        ]
        if win_durations:
            metrics.avg_winning_duration_days = (
                sum(win_durations) / len(win_durations)
            )
        if loss_durations:
            metrics.avg_losing_duration_days = (
                sum(loss_durations) / len(loss_durations)
            )

        # --- Equity-based metrics ---
        if equity_curve and len(equity_curve) > 1:
            equities = [e for _, e in equity_curve]

            # Drawdown
            dd = _calculate_drawdown(equities)
            metrics.max_drawdown = dd.max_drawdown
            metrics.max_drawdown_pct = dd.max_drawdown_pct

            # Returns
            daily_returns = [
                (equities[i] - equities[i - 1]) / equities[i - 1]
                for i in range(1, len(equities))
                if equities[i - 1] != 0
            ]

            if daily_returns:
                # Annualized return
                total_return_ratio = equities[-1] / equities[0]
                n_days = len(daily_returns)
                if n_days > 0 and total_return_ratio > 0:
                    metrics.annualized_return_pct = (
                        (total_return_ratio ** (trading_days_per_year / n_days) - 1)
                        * 100.0
                    )

                # Sharpe
                avg_return = sum(daily_returns) / len(daily_returns)
                std_return = _std(daily_returns)
                daily_rf = risk_free_rate / trading_days_per_year
                if std_return > 0:
                    metrics.sharpe_ratio = (
                        (avg_return - daily_rf)
                        / std_return
                        * math.sqrt(trading_days_per_year)
                    )

                # Sortino
                downside = [r for r in daily_returns if r < 0]
                downside_std = _std(downside) if downside else 0.0
                if downside_std > 0:
                    metrics.sortino_ratio = (
                        (avg_return - daily_rf)
                        / downside_std
                        * math.sqrt(trading_days_per_year)
                    )

                # Calmar
                if metrics.max_drawdown_pct > 0:
                    metrics.calmar_ratio = (
                        metrics.annualized_return_pct / metrics.max_drawdown_pct
                    )

        return metrics

    def summary(self) -> str:
        """Human-readable performance summary."""
        lines = [
            "=" * 50,
            "  BACKTEST PERFORMANCE REPORT",
            "=" * 50,
            f"  Total Return:        ${self.total_return:>12,.2f} ({self.total_return_pct:>+.2f}%)",
            f"  Annualized Return:   {self.annualized_return_pct:>+12.2f}%",
            f"  Total Trades:        {self.total_trades:>12d}",
            f"  Win Rate:            {self.win_rate:>12.1f}%",
            "-" * 50,
            f"  Avg Win:             ${self.avg_win:>12,.2f}",
            f"  Avg Loss:            ${self.avg_loss:>12,.2f}",
            f"  Largest Win:         ${self.largest_win:>12,.2f}",
            f"  Largest Loss:        ${self.largest_loss:>12,.2f}",
            f"  Profit Factor:       {self.profit_factor:>12.2f}",
            f"  Expectancy:          ${self.expectancy:>12,.2f}",
            "-" * 50,
            f"  Sharpe Ratio:        {self.sharpe_ratio:>12.2f}",
            f"  Sortino Ratio:       {self.sortino_ratio:>12.2f}",
            f"  Calmar Ratio:        {self.calmar_ratio:>12.2f}",
            f"  Max Drawdown:        ${self.max_drawdown:>12,.2f} ({self.max_drawdown_pct:.2f}%)",
            "-" * 50,
            f"  Max Consec. Wins:    {self.max_consecutive_wins:>12d}",
            f"  Max Consec. Losses:  {self.max_consecutive_losses:>12d}",
            f"  Avg Trade Duration:  {self.avg_trade_duration_days:>12.1f} days",
            "-" * 50,
            f"  Long Trades:  {self.long_trades:>5d}  |  PnL: ${self.long_pnl:>10,.2f}",
            f"  Short Trades: {self.short_trades:>5d}  |  PnL: ${self.short_pnl:>10,.2f}",
            "=" * 50,
        ]
        return "\n".join(lines)

    def equity_curve(self, portfolio: Portfolio) -> list[tuple[datetime, float]]:
        """Return the raw equity curve from the portfolio."""
        return portfolio.equity_curve


def _max_consecutive(pnls: list[float], positive: bool) -> int:
    """Count max consecutive wins or losses."""
    max_streak = 0
    current = 0
    for p in pnls:
        if (positive and p > 0) or (not positive and p < 0):
            current += 1
            max_streak = max(max_streak, current)
        else:
            current = 0
    return max_streak


def _std(values: list[float]) -> float:
    """Population standard deviation."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / len(values)
    return math.sqrt(variance)


def _calculate_drawdown(equities: list[float]) -> DrawdownInfo:
    """Calculate drawdown from equity curve."""
    info = DrawdownInfo()
    if not equities:
        return info

    peak = equities[0]
    for equity in equities:
        if equity > peak:
            peak = equity
        dd = peak - equity
        dd_pct = (dd / peak * 100.0) if peak > 0 else 0.0

        if dd > info.max_drawdown:
            info.max_drawdown = dd
            info.max_drawdown_pct = dd_pct

    info.current_drawdown = peak - equities[-1]
    info.current_drawdown_pct = (
        (info.current_drawdown / peak * 100.0) if peak > 0 else 0.0
    )
    return info
