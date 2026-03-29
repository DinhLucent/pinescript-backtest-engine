import sys
import subprocess
import csv
from datetime import datetime
from pathlib import Path

# Add parent dir to path so we can import the library without installation
engine_dir = Path(__file__).parent.parent
sys.path.append(str(engine_dir))

from pinescript_backtest import BacktestEngine, DataFeed
from pinescript_backtest.data_feed import Timeframe
# Import the existing example strategy
from examples.rsi_mean_reversion import RSIMeanReversion

def main():
    ticker = "AAPL"
    period = "1y"
    interval = "1d"
    csv_file = "downloaded_data.csv"
    
    # Check if backtest-data-fetcher exists
    fetcher_dir = engine_dir.parent / "backtest-data-fetcher"
    fetcher_script = fetcher_dir / "src" / "main.py"
    
    if not fetcher_script.exists():
        print(f"Error: Could not find backtest-data-fetcher at {fetcher_script}")
        sys.exit(1)
        
    print(f"1. Using backtest-data-fetcher to download {ticker}...")
    subprocess.run([
        sys.executable, str(fetcher_script),
        "--ticker", ticker,
        "--period", period,
        "--interval", interval,
        "--output", csv_file
    ], check=True)
    
    print("2. Parsing downloaded data...")
    timestamps, opens, highs, lows, closes, volumes = [], [], [], [], [], []
    
    with open(csv_file, 'r', newline='') as f:
        reader = csv.reader(f)
        # Skip header: Date,Open,High,Low,Close,Adj Close,Volume
        header = next(reader)
        # Sometimes yfinance has multi-index headers, let's skip strings starting with "Price" or similar
        for check_header in range(2):
            # Safe peek to handle yfinance 0.2.x formatting
            pass
        
        for row in reader:
            if len(row) < 7:
                continue
            try:
                # Handle varying datetime formats like "2023-01-01 00:00:00" or just "2023-01-01"
                dt_str = row[0].split()[0] # basic daily
                ts = datetime.strptime(dt_str, "%Y-%m-%d")
                o = float(row[1])
                h = float(row[2])
                l = float(row[3])
                c = float(row[4])
                v = float(row[6]) # Volume is usually the last column
                
                timestamps.append(ts)
                opens.append(o)
                highs.append(h)
                lows.append(l)
                closes.append(c)
                volumes.append(v)
            except ValueError:
                # Additional header rows in recent yfinance updates
                continue
                
    print(f"   Loaded {len(timestamps)} rows.")
    
    print("3. Building DataFeed...")
    data = DataFeed.from_lists(
        timestamps, opens, highs, lows, closes, volumes,
        symbol=ticker, timeframe=Timeframe.D1
    )
    
    print("4. Running RSIMeanReversion Backtest...")
    engine = BacktestEngine()
    strategy = RSIMeanReversion()
    
    result = engine.run(strategy, data)
    
    print("\n--- Backtest Results ---")
    print(result.metrics.summary())

if __name__ == "__main__":
    main()
