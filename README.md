# A 股风险调整动量实验

本项目用 126 个交易日的累计收益除以 20 日年化波动率，为固定股票池计算动量得分，并提供排名、因子评估和组合回测的 Jupyter Notebook。参数和默认股票池集中在 `src/strategy_config.py`。

## 运行

建议使用 Python 3.12 或更新版本。在项目根目录进入虚拟环境并安装依赖。

```powershell
python -m pip install -r requirements.txt
```

| Notebook | 用法 |
| --- | --- |
| [策略与配置](notebooks/strategy.ipynb) | 用内置演示数据查看共用评分和回测函数。 |
| [因子检验与回测](notebooks/validate_video_workflow.ipynb) | 读取本地 `data/prices.csv`。文件缺失时自动使用内置演示数据，可直接运行。 |
| [股票排名](notebooks/rank_next_sessions.ipynb) | 设置已收盘日和观察日期，指定本地行情文件或将 `fetch_live` 设为 `True` 后请求公开日线。 |
| [下载收盘价](notebooks/download_prices.ipynb) | 有本地行情时可直接读取。若需下载，用 `download_from_yahoo=True`，并设置股票代码和起始日。 |
| [净值与回撤](notebooks/stock_momentum_strategy.ipynb) | 展示策略和基准的对照图。 |
| [报告草稿生成](notebooks/build_term_paper.ipynb) | 先运行因子检验与回测，再生成草稿、图表和简版 Notebook。 |

在 VS Code 打开整个仓库，打开 Notebook 后选择已安装依赖的 Python 内核并全部运行。公开仓库只分发代码。自备行情 CSV 时，第一列为日期，其他列为股票代码对应的复权收盘价。默认排名需要 127 个交易日的完整窗口，历史回测默认要求至少两只股票各有 252 条有效价格记录。

## 研究口径

Rank IC 采用信号日得分和下一交易日收益的 Spearman 相关。组合设计为按月选股，目前自然月末休市时可能跳过调仓。模拟回测用于说明流程。因子在实际市场的预测能力需用独立真实数据验证。
