import yfinance as yf
import pandas as pd
from pathlib import Path
from src.strategy import DEFAULT_TICKERS, backtest, performance_metrics

project = Path.cwd().parent
prices_file = project / "data" / "prices.csv"

# 下载复权收盘价。股票池可在这里替换为你选择的股票名单。
prices = yf.download(DEFAULT_TICKERS, start="2016-01-01", auto_adjust=True, progress=False)["Close"]
if isinstance(prices, pd.Series):
    prices = prices.to_frame()
prices = prices.dropna(axis=1, how="all").ffill().dropna(how="all")
prices.columns = [str(c) for c in prices.columns]
prices.to_csv(prices_file, encoding="utf-8-sig")
prices.head()

from src.strategy import calculate_weights
result, weights, momentum, volatility, score = backtest(prices)
metrics = performance_metrics(result["net_return"], result["equity"])
metrics

# 基准策略
benchmark_return = prices["600519.SS"].pct_change().fillna(0) if "600519.SS" in prices else prices.pct_change().mean(axis=1).fillna(0)
benchmark_equity = (1 + benchmark_return).cumprod()
benchmark_metrics = performance_metrics(benchmark_return, benchmark_equity)
pd.DataFrame({"动量轮动": metrics, "基准": benchmark_metrics})

import matplotlib.pyplot as plt
plt.figure(figsize=(12, 5))
plt.plot(result.index, result["equity"], label="个股动量轮动")
plt.plot(benchmark_equity.index, benchmark_equity, label="基准")
plt.title("策略净值曲线")
plt.legend()
plt.grid(alpha=.3)
plt.show()

plt.figure(figsize=(12, 4))
drawdown = result["equity"] / result["equity"].cummax() - 1
plt.fill_between(drawdown.index, drawdown, 0, alpha=.35)
plt.title("策略回撤")
plt.grid(alpha=.3)
plt.show()

# 样本外检验
out_of_sample = result.loc["2023":]
performance_metrics(out_of_sample["net_return"], out_of_sample["equity"] / out_of_sample["equity"].iloc[0])

# 稳健性检验
rows = []
for n in [5, 10, 15]:
    r, *_ = backtest(prices, top_n=n)
    m = performance_metrics(r["net_return"], r["equity"])
    m["top_n"] = n
    rows.append(m)
pd.DataFrame(rows).set_index("top_n")
