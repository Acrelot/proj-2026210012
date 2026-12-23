"""Export a dated momentum ranking from real adjusted daily close prices."""

from __future__ import annotations

import argparse
from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from src.strategy import calculate_signals
from src.strategy_config import DEFAULT_CONFIG, StrategyConfig


ROOT = Path(__file__).resolve().parent
TENCENT_KLINE = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"


def download_rank_prices(as_of: date, *, config: StrategyConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """Read the Tencent Finance forward-adjusted daily close for each ticker."""
    china_now = datetime.now(timezone(timedelta(hours=8)))
    if as_of > china_now.date() or (
        as_of == china_now.date() and china_now.time() < time(15, 0)
    ):
        raise ValueError("行情截止日应为已经收盘的交易日（北京时间）。")

    start = as_of - timedelta(days=max(270, config.required_history * 2 + 16))
    count = max(250, config.required_history)
    closes = []
    for ticker in config.tickers:
        code, market = ticker.split(".")
        symbol = ("sh" if market == "SS" else "sz") + code
        query = urlencode({"param": f"{symbol},day,{start},{as_of},{count},qfq"})
        with urlopen(f"{TENCENT_KLINE}?{query}", timeout=10) as response:
            payload = json.load(response)
        rows = (payload.get("data") or {}).get(symbol, {}).get("qfqday")
        if payload.get("code") != 0 or not rows:
            raise ValueError(f"腾讯财经未返回 {ticker} 的前复权日线。")
        series = pd.Series(
            [float(row[2]) for row in rows],
            index=pd.to_datetime([row[0] for row in rows], format="%Y-%m-%d"),
            name=ticker,
        )
        closes.append(series.loc[series.index <= pd.Timestamp(as_of)])
    return pd.concat(closes, axis=1).sort_index().rename_axis("Date")


def rank_as_of(prices: pd.DataFrame, as_of: date, *, config: StrategyConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    cutoff = pd.Timestamp(as_of)
    history = prices.sort_index().loc[:cutoff]
    if history.empty or history.index[-1] != cutoff:
        latest = history.index[-1].date() if not history.empty else "无"
        raise ValueError(f"缺少 {as_of} 的行情，截止该日最新记录为 {latest}。")
    history = history.tail(config.required_history).reindex(columns=list(config.tickers))
    if len(history) < config.required_history:
        raise ValueError(f"至少需要 {config.required_history} 行交易日收盘价。")

    complete = (np.isfinite(history) & history.gt(0)).all()
    momentum, volatility, score = calculate_signals(history.loc[:, complete], config)
    ranking = pd.DataFrame(index=pd.Index(config.tickers, name="ticker"))
    momentum_column = f"momentum_{config.lookback}d"
    volatility_column = f"annual_volatility_{config.volatility_window}d"
    ranking[momentum_column] = momentum.iloc[-1]
    ranking[volatility_column] = volatility.iloc[-1]
    ranking["score"] = score.iloc[-1]
    if ranking["score"].notna().sum() < 2:
        raise ValueError("有效因子得分不足两只，无法做横截面排序。")
    ranking = ranking.sort_values("score", ascending=False, kind="stable")
    ranking["rank"] = ranking["score"].rank(ascending=False, method="first").astype("Int64")
    ranking["momentum_positive"] = ranking[momentum_column].gt(0).astype("boolean").where(
        ranking["score"].notna()
    )
    return ranking[["rank", "score", momentum_column, volatility_column, "momentum_positive"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="用已收盘复权日线输出动量强弱排名")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, default=ROOT / "data" / "prices.csv")
    source.add_argument("--fetch", action="store_true", help="下载腾讯财经前复权日线")
    parser.add_argument("--as-of", type=date.fromisoformat, required=True, help="最后一个已收盘交易日")
    parser.add_argument("--targets", nargs="+", type=date.fromisoformat, required=True,
                        help="要观察的交易日，由交易所日历确认")
    args = parser.parse_args()

    if sorted(set(args.targets)) != args.targets or args.targets[0] <= args.as_of:
        parser.error("观察日期须按升序且各不相同，并晚于行情截止日。")
    try:
        if args.fetch:
            prices = download_rank_prices(args.as_of)
        else:
            if not args.input.is_file():
                parser.error(f"缺少真实行情文件 {args.input}。请用 --fetch 下载或指定 --input。")
            prices = pd.read_csv(args.input, index_col=0)
            prices.index = pd.to_datetime(prices.index, format="%Y-%m-%d", errors="raise")
        if not prices.index.is_unique:
            raise ValueError("行情包含重复日期。")
        ranking = rank_as_of(prices.apply(pd.to_numeric, errors="coerce"), args.as_of)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    ranking.insert(0, "signal_date", args.as_of.isoformat())
    ranking.insert(1, "observation_dates", ",".join(d.isoformat() for d in args.targets))
    suffix = "_".join(day.isoformat() for day in args.targets)
    output = ROOT / "results" / "daily_ranking" / f"{args.as_of}_for_{suffix}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    input_path = args.input
    if args.fetch:
        input_path = ROOT / "data" / f"tencent_qfq_{args.as_of}.csv"
        input_path.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(input_path, encoding="utf-8-sig")
    ranking.insert(2, "price_file", input_path.name)
    ranking.to_csv(output, encoding="utf-8-sig", float_format="%.8f")
    print(ranking.iloc[:, 3:].round(4).to_string())
    print(f"有效排名：{ranking['rank'].notna().sum()}/{len(ranking)}")
    print(f"已保存：{output}")


if __name__ == "__main__":
    main()
