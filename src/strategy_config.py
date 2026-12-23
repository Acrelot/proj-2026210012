from dataclasses import dataclass


@dataclass(frozen=True)
class StrategyConfig:
    tickers: tuple[str, ...] = (
        "600519.SS", "601318.SS", "600036.SS", "000858.SZ", "000333.SZ",
        "600276.SS", "300750.SZ", "601012.SS", "002594.SZ", "000651.SZ",
        "600900.SS", "601888.SS", "600030.SS", "000001.SZ", "002415.SZ",
    )
    factor: str = "risk_adjusted_momentum"
    lookback: int = 126
    volatility_window: int = 20
    positive_momentum_only: bool = True
    top_n: int = 10
    cost_rate: float = 0.002

    def __post_init__(self):
        if self.lookback < 1 or self.volatility_window < 2:
            raise ValueError("动量窗口至少为 1，波动率窗口至少为 2。")
        if self.top_n < 1 or self.cost_rate < 0:
            raise ValueError("持仓上限必须为正，交易成本率必须非负。")

    @property
    def required_history(self):
        # One extra close is needed to compute the first daily return.
        return max(self.lookback, self.volatility_window) + 1


DEFAULT_CONFIG = StrategyConfig()
