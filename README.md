# PineScript Backtest Engine

Advanced backtesting framework for trading strategies, designed to be compatible with PineScript v5 logic.

## Features

- **PineScript v5 Logic**: Familiar strategy entry/close semantics.
- **Rich Indicators**: Built-in implementations for SMA, EMA, RSI, MACD, Bollinger Bands, ATR, Stochastic, and more.
- **Realistic Simulation**: Accounts for commission, slippage, and position pyramiding.
- **Deep Analytics**: Comprehensive performance reports including Sharpe Ratio, Sortino Ratio, Calmar Ratio, and Drawdowns.
- **Zero Dependencies**: Core engine and indicators are pure Python (no pandas/numpy required for basic use).

## Quick Start

```python
from pinescript_backtest import BacktestEngine, Strategy, DataFeed, SignalType
from pinescript_backtest.indicators import sma

class MyStrategy(Strategy):
    def on_bar(self, bar_index, data):
        # Calculate moving averages
        sma20 = sma(data.closes[:bar_index+1], 20)[-1]
        sma50 = sma(data.closes[:bar_index+1], 50)[-1]
        
        if sma20 and sma50:
            if sma20 > sma50 and not self.portfolio.has_open_long():
                self.entry(SignalType.LONG, comment="Golden Cross")
            elif sma20 < sma50 and self.portfolio.has_open_long():
                self.close(comment="Death Cross")

# Load data and run
data = DataFeed.from_csv("ohlcv.csv")
engine = BacktestEngine()
result = engine.run(MyStrategy(), data)

print(result.metrics.summary())
```

## Project Structure

- `pinescript_backtest/`: Core library
  - `engine.py`: Execution loop
  - `indicators.py`: Technical indicators
  - `portfolio.py`: Position and P&L tracking
  - `metrics.py`: Performance analytics
- `tests/`: Comprehensive test suite
- `examples/`: Example trading strategies

## License

MIT
