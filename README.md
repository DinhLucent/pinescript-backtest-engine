# pinescript-backtest-engine

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![TradingView](https://img.shields.io/badge/Logic-PineScript_v5-brightgreen?logo=tradingview)
![License](https://img.shields.io/badge/License-MIT-green)

A lightweight, zero-dependency backtesting engine built for technical traders. It mirrors the core logic patterns of TradingView's PineScript v5 entirely in Python, providing a robust bridge for migrating strategies from simple charts to complex quant research systems.

## Key Features

- **PineScript v5 Compatible**: Implements `sma`, `ema`, `rsi`, `macd`, `bollinger_bands`, `atr`, and `stochastic` using Wilder's and SMA smoothing exactly as they appear in TradingView.
- **Bar-by-Bar Simulation**: Precise event-driven loop that processes each historical bar, maintaining state and handling signals with high fidelity.
- **Automated Risk Management**: Built-in, intra-bar automated Stop-Loss and Take-Profit execution with synthetic signal emission.
- **Full Performance Metrics**: Advanced analytics including Sharpe Ratio, Sortino Ratio, Max Drawdown (both $ and %), Profit Factor, and Expectancy.
- **Equity Curve Analytics**: Export full equity time-series for visual plotting and portfolio tracking.
- **Realistic Execution**: Simulates brokerage fees (commissions) and slippage (bid-ask spread) for conservative profit estimation.

## Quick Start

### Run a RSI Mean Reversion Strategy

```python
from pinescript_backtest.engine import BacktestEngine
from pinescript_backtest.strategy import Strategy, SignalType
from pinescript_backtest.indicators import rsi, crossover, crossunder
from pinescript_backtest.data_feed import DataFeed

class RSIMeanReversion(Strategy):
    def on_bar(self, i, data):
        # Calculate 14-period RSI
        r = rsi(data.closes[:i+1], 14)[-1]
        if r is None: return

        # Strategy Logic
        if r < 30: # Oversold
            self.entry(SignalType.LONG, comment="Oversold RSI")
        elif r > 70: # Overbought
            self.close(SignalType.EXIT_ALL, comment="Overbought RSI")

# Setup engine with automated 2% Stop Loss
engine = BacktestEngine()
strategy = RSIMeanReversion(stop_loss_pct=2.0)
data = DataFeed.from_csv("path/to/data.csv")

result = engine.run(strategy, data)
print(result.metrics.summary())
```

## How it works — module by module

### `pinescript_backtest/indicators.py` — The Math Engine

Provides high-performance, pure-Python implementations of common technical indicators. Optimized for sequential bar access without requiring heavy-weight libraries like Pandas or NumPy for core calculations.

### `pinescript_backtest/engine.py` — The Simulator

The core simulation loop. It handles:
1. **Intra-bar Risk Checking**: Checks if current bar's Low hits Stop Loss or High hits Take Profit.
2. **Signal Selection**: Manages pyramiding and long/short conflicts.
3. **P&L Accounting**: Updates portfolio equity at every bar close.

## Project Structure

```
pinescript-backtest-engine/
├── pinescript_backtest/    # Core Package
│   ├── engine.py           # Simulation Loop
│   ├── indicators.py       # Technical Indicators (TA)
│   ├── strategy.py         # Strategy Base & Signals
│   ├── portfolio.py        # Position & Cash Tracking
│   ├── metrics.py          # Risk & Return Analytics
│   └── data_feed.py        # OHLCV Loading (CSV/Lists)
├── tests/                  # Verification Suite
├── examples/               # Strategy templates
├── LICENSE
└── README.md
```

## Installation

```bash
git clone https://github.com/DinhLucent/pinescript-backtest-engine.git
cd pinescript-backtest-engine
pip install -r requirements.txt
```

## Running Tests

```bash
python -m pytest tests/test_engine.py -v
```

## License

MIT License — see [LICENSE](LICENSE)

---
Built by [DinhLucent](https://github.com/DinhLucent)
