from dataclasses import replace

import numpy as np
import pandas as pd

from src.strategy_config import DEFAULT_CONFIG, StrategyConfig

DEFAULT_TICKERS = list(DEFAULT_CONFIG.tickers)


def calculate_signals(prices, config: StrategyConfig = DEFAULT_CONFIG):
    """Return momentum, annualized volatility, and the chosen ranking score."""
    returns = prices.pct_change()
    momentum = prices / prices.shift(config.lookback) - 1
    volatility = returns.rolling(config.volatility_window).std() * np.sqrt(252)
    if config.factor == "risk_adjusted_momentum":
        score = momentum / volatility.replace(0, np.nan)
    elif config.factor == "momentum":
        score = momentum
    else:
        raise ValueError(f"未知评分规则：{config.factor}")
    return momentum, volatility, score


def select_weights(score, momentum, config: StrategyConfig = DEFAULT_CONFIG):
    """Apply the portfolio rules to the scores for each date."""
    candidates = score.where(momentum.gt(0)) if config.positive_momentum_only else score
    ranked = candidates.rank(axis=1, ascending=False, method="first")
    selected = ranked.le(config.top_n)
    weights = selected.astype(float).div(selected.sum(axis=1).replace(0, np.nan), axis=0)
    return weights.fillna(0)


def calculate_weights(prices, lookback=None, volatility_window=None, top_n=None, *, config=DEFAULT_CONFIG):
    overrides = {
        "lookback": lookback,
        "volatility_window": volatility_window,
        "top_n": top_n,
    }
    config = replace(config, **{name: value for name, value in overrides.items() if value is not None})
    momentum, volatility, score = calculate_signals(prices, config)
    weights = select_weights(score, momentum, config)
    return weights, momentum, volatility, score


def backtest(prices, top_n=None, cost_rate=None, *, config=DEFAULT_CONFIG):
    weights, momentum, volatility, score = calculate_weights(prices, top_n=top_n, config=config)
    month_end = prices.resample("ME").last().index
    monthly_weights = weights.reindex(month_end).ffill()
    daily_weights = monthly_weights.reindex(prices.index).ffill().shift(1).fillna(0)
    daily_returns = prices.pct_change().fillna(0)
    gross = (daily_weights * daily_returns).sum(axis=1)
    turnover = daily_weights.diff().abs().sum(axis=1).fillna(0)
    costs = turnover * (config.cost_rate if cost_rate is None else cost_rate)
    net = gross - costs
    equity = (1 + net).cumprod()
    return pd.DataFrame({"gross_return": gross, "turnover": turnover, "cost": costs, "net_return": net, "equity": equity}), daily_weights, momentum, volatility, score

def performance_metrics(returns, equity):
    years = len(returns) / 252
    annual_return = equity.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
    annual_vol = returns.std() * np.sqrt(252)
    sharpe = annual_return / annual_vol if annual_vol else np.nan
    drawdown = equity / equity.cummax() - 1
    return pd.Series({
        "annual_return": annual_return,
        "annual_volatility": annual_vol,
        "sharpe": sharpe,
        "max_drawdown": drawdown.min(),
        "win_rate": (returns > 0).mean(),
        "rebalance_days": int((returns != 0).sum()),
    })
