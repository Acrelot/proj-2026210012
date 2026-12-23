"""Download adjusted daily close prices for the project's stock pool."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from src.strategy import DEFAULT_TICKERS


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_FILE = PROJECT_ROOT / "data" / "prices.csv"


def main() -> None:
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    raw = yf.download(
        DEFAULT_TICKERS,
        start="2016-01-01",
        end=None,
        auto_adjust=True,
        progress=False,
        threads=False,
        group_by="column",
    )

    if raw.empty:
        raise RuntimeError("没有下载到数据，请检查网络、股票代码或数据源状态")

    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if isinstance(close, pd.Series):
        close = close.to_frame()

    close = close.dropna(axis=1, how="all").ffill().dropna(how="all")
    close.columns = [str(column) for column in close.columns]
    close.index.name = "Date"

    if close.shape[1] < 2:
        raise RuntimeError("有效股票数量少于 2 只，无法进行组合回测")

    close.to_csv(OUTPUT_FILE, encoding="utf-8-sig")
    print(f"已保存 {close.shape[1]} 只股票、{len(close)} 个交易日")
    print(f"文件位置：{OUTPUT_FILE}")


if __name__ == "__main__":
    main()
