"""Validate the six-step factor research workflow from the reference video.

The script uses the project's momentum factor as a concrete example:
data -> cleaning -> factor construction -> factor evaluation -> portfolio
backtest -> result analysis.

Run from the project root with::

    python validate_video_workflow.py

If ``data/prices.csv`` is absent, deterministic demo prices are generated so
the complete pipeline can still be checked. Replace that file with real
adjusted close prices for an empirical result.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.strategy import backtest, calculate_weights, performance_metrics
from src.strategy_config import DEFAULT_CONFIG


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_ROOT / "data" / "prices.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "video_workflow"


def generate_demo_prices(seed: int = 20261219) -> pd.DataFrame:
    """Create deterministic price data for a local smoke test."""

    dates = pd.bdate_range("2016-01-04", "2024-12-31")
    tickers = [f"DEMO_{i:02d}" for i in range(15)]
    rng = np.random.default_rng(seed)
    market = rng.normal(0.00015, 0.008, len(dates))
    idiosyncratic = rng.normal(0, 0.012, (len(dates), len(tickers)))
    drift = np.linspace(0.00005, 0.00035, len(tickers))
    returns = market[:, None] * 0.35 + idiosyncratic + drift
    prices = 100 * np.exp(np.cumsum(returns, axis=0))
    return pd.DataFrame(prices, index=dates, columns=tickers)


def load_prices(path: Path, use_demo: bool = False) -> tuple[pd.DataFrame, str]:
    """Load prices from CSV or generate the deterministic fallback dataset."""

    if path.exists() and not use_demo:
        prices = pd.read_csv(path, index_col=0, parse_dates=True)
        source = str(path)
    else:
        prices = generate_demo_prices()
        source = "内置演示数据"

    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()
    prices.columns = [str(column) for column in prices.columns]
    prices = prices.apply(pd.to_numeric, errors="coerce")
    return prices, source


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Apply the minimum cleaning needed by the factor and backtest code."""

    cleaned = prices[~prices.index.duplicated(keep="last")]
    cleaned = cleaned.dropna(axis=1, how="all").ffill().dropna(how="all")
    cleaned = cleaned.loc[:, cleaned.notna().sum() >= 252]
    if cleaned.shape[1] < 2:
        raise ValueError("至少需要两只股票且每只股票至少有 252 个有效交易日")
    return cleaned


def factor_evaluation(
    prices: pd.DataFrame,
    score: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Evaluate the factor with next-day cross-sectional IC.

    The one-day shift ensures that the factor at date t is compared with the
    return at t+1, avoiding a look-ahead comparison with the same day's return.
    """

    next_returns = prices.pct_change().shift(-1)
    ic = score.corrwith(next_returns, axis=1, method="spearman").dropna()
    ic_summary = pd.Series(
        {
            "mean_ic": ic.mean(),
            "ic_std": ic.std(),
            "ic_ir": ic.mean() / ic.std() if ic.std() else np.nan,
            "positive_ic_ratio": (ic > 0).mean(),
            "observations": int(ic.size),
        }
    )
    return ic, ic_summary


def metrics_frame(
    returns: pd.Series,
    equity: pd.Series,
    label: str,
) -> pd.DataFrame:
    metrics = performance_metrics(returns, equity).rename(label)
    return metrics.to_frame()


def main() -> None:
    parser = argparse.ArgumentParser(description="验证量化因子研究六步流程")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--demo", action="store_true", help="强制使用内置演示数据")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    # 1. 数据获取
    raw_prices, source = load_prices(args.input, args.demo)

    # 2. 数据预处理
    prices = clean_prices(raw_prices)

    # 3. 因子构建
    weights, momentum, volatility, score = calculate_weights(prices)

    # 4. 因子评估
    ic, ic_summary = factor_evaluation(prices, score)

    # 5. 组合回测
    result, daily_weights, _, _, _ = backtest(prices)
    strategy_metrics = metrics_frame(result["net_return"], result["equity"], "动量轮动")

    benchmark_return = prices.pct_change().mean(axis=1).fillna(0)
    benchmark_equity = (1 + benchmark_return).cumprod()
    benchmark_metrics = metrics_frame(benchmark_return, benchmark_equity, "全股票等权基准")

    # 6. 结果分析
    metrics = pd.concat([strategy_metrics, benchmark_metrics], axis=1)
    out_of_sample_start = int(len(result) * 0.7)
    out_of_sample = result.iloc[out_of_sample_start:]
    oos_equity = out_of_sample["equity"] / out_of_sample["equity"].iloc[0]
    oos_metrics = performance_metrics(out_of_sample["net_return"], oos_equity)

    robustness_rows = []
    for top_n in (5, 10, 15):
        for cost_rate in (0.0, 0.002, 0.004):
            test_result, *_ = backtest(prices, top_n=top_n, cost_rate=cost_rate)
            test_metrics = performance_metrics(
                test_result["net_return"], test_result["equity"]
            )
            robustness_rows.append(
                {
                    "top_n": top_n,
                    "cost_rate": cost_rate,
                    "annual_return": test_metrics["annual_return"],
                    "sharpe": test_metrics["sharpe"],
                    "max_drawdown": test_metrics["max_drawdown"],
                }
            )

    metrics.to_csv(args.output / "metrics.csv", encoding="utf-8-sig")
    ic.to_frame("daily_ic").to_csv(args.output / "factor_ic.csv", encoding="utf-8-sig")
    ic_summary.to_frame("value").to_csv(args.output / "factor_ic_summary.csv", encoding="utf-8-sig")
    result.to_csv(args.output / "strategy_equity.csv", encoding="utf-8-sig")
    benchmark_equity.rename("benchmark_equity").to_csv(
        args.output / "benchmark_equity.csv", encoding="utf-8-sig"
    )
    daily_weights.to_csv(args.output / "daily_weights.csv", encoding="utf-8-sig")
    pd.DataFrame(robustness_rows).to_csv(
        args.output / "robustness.csv", index=False, encoding="utf-8-sig"
    )

    summary = {
        "source": source,
        "strategy_config": asdict(DEFAULT_CONFIG),
        "date_start": prices.index.min().date().isoformat(),
        "date_end": prices.index.max().date().isoformat(),
        "trading_days": int(len(prices)),
        "assets": int(prices.shape[1]),
        "factor_mean_ic": float(ic_summary["mean_ic"]),
        "factor_ic_ir": float(ic_summary["ic_ir"]),
        "strategy_annual_return": float(strategy_metrics.loc["annual_return", "动量轮动"]),
        "benchmark_annual_return": float(benchmark_metrics.loc["annual_return", "全股票等权基准"]),
        "strategy_sharpe": float(strategy_metrics.loc["sharpe", "动量轮动"]),
        "benchmark_sharpe": float(benchmark_metrics.loc["sharpe", "全股票等权基准"]),
        "out_of_sample_start": out_of_sample.index.min().date().isoformat(),
        "out_of_sample_annual_return": float(oos_metrics["annual_return"]),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("六步流程验证完成")
    print(f"数据来源：{source}")
    print(f"样本区间：{summary['date_start']} 至 {summary['date_end']}")
    print(f"资产数量：{summary['assets']}，交易日：{summary['trading_days']}")
    print("\n绩效比较")
    print(metrics.round(4).to_string())
    print("\n因子评估")
    print(ic_summary.round(4).to_string())
    print("\n样本外年化收益：{:.2%}".format(oos_metrics["annual_return"]))
    print(f"结果目录：{args.output}")


if __name__ == "__main__":
    main()
