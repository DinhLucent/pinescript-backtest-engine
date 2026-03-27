"""
Example: RSI Mean Reversion Strategy.

Logic:
1. Buy when RSI(14) crosses below 30 (Oversold).
2. Sell when RSI(14) crosses above 70 (Overbought).
"""

import sys
from pathlib import Path
from datetime import datetime, timedelta

# Add parent dir to path so we can import the library without installation
sys.path.append(str(Path(__file__).parent.parent))

from pinescript_backtest import BacktestEngine, Strategy, DataFeed, SignalType, OHLCV, Timeframe
from pinescript_backtest.indicators import rsi, crossunder, crossover

class RSIMeanReversion(Strategy):
    def __init__(self):
        super().__init__(
            name="RSI Mean Reversion",
            initial_capital=10000.0,
            commission_pct=0.05,
            slippage_pct=0.02
        )
        self.rsi_length = 14
        self.oversold = 30
        self.overbought = 70

    def on_bar(self, bar_index, data):
        if bar_index < self.rsi_length:
            return

        # Calculate RSI for all bars up to now
        rsi_vals = rsi(data.closes[:bar_index + 1], self.rsi_length)
        current_rsi = rsi_vals[-1]
        prev_rsi = rsi_vals[-2] if len(rsi_vals) > 1 else None

        if current_rsi is None or prev_rsi is None:
            return

        # Entry Long: RSI crosses above 30 (coming from oversold)
        if prev_rsi < self.oversold and current_rsi >= self.oversold:
            if not self._portfolio_has_long():
                self.entry(SignalType.LONG, comment="RSI Oversold Entry")

        # Exit Long: RSI crosses above 70 (overbought) or below 25 (stop loss)
        elif self._portfolio_has_long():
            if current_rsi > self.overbought:
                self.close(comment="RSI Overbought Exit")
            elif current_rsi < 25:
                self.close(comment="RSI Deep Oversold SL")

    def _portfolio_has_long(self):
        # Note: Strategy base class would usually expose portfolio, 
        # but for this example we'll check it via the engine's bound portfolio or state
        # In our implementation, BacktestEngine manages the portfolio. 
        # The strategy can track its own state.
        return getattr(self, "_has_long", False)

    def on_bar_completed(self, signal):
        if signal.signal_type == SignalType.LONG:
            self._has_long = True
        elif signal.signal_type in [SignalType.EXIT_LONG, SignalType.EXIT_ALL]:
            self._has_long = False

def generate_mock_data(n_days=100):
    """Generate some oscillating price data."""
    import math
    base_price = 100.0
    timestamps = [datetime(2024, 1, 1) + timedelta(days=i) for i in range(n_days)]
    opens = []
    highs = []
    lows = []
    closes = []
    
    for i in range(n_days):
        # Create a wave pattern
        price = base_price + 10 * math.sin(i * 0.2) + (i * 0.1)
        closes.append(price)
        opens.append(price * 0.99)
        highs.append(price * 1.02)
        lows.append(price * 0.97)
        
    return DataFeed.from_lists(
        timestamps, opens, highs, lows, closes, 
        symbol="BTCUSD", timeframe=Timeframe.D1
    )

if __name__ == "__main__":
    # 1. Setup data
    data = generate_mock_data(200)
    print(f"Generated {len(data)} bars for {data.symbol}")

    # 2. Setup engine and strategy
    engine = BacktestEngine()
    strategy = RSIMeanReversion()

    # 3. Run backtest
    print(f"Starting backtest: {strategy.name}...")
    result = engine.run(strategy, data)

    # 4. Show results
    print(result.metrics.summary())
