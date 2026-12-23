"""Build the term-paper draft, figures, and reusable notebook."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
import nbformat as nbf
import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "video_workflow"
OUTPUT = ROOT / "output"
FIGURES = OUTPUT / "figures"
PDF_DIR = OUTPUT / "pdf"
NOTEBOOK = ROOT / "notebooks" / "term_paper_momentum.ipynb"

FONT_PATH = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT = FontProperties(fname=str(FONT_PATH)) if FONT_PATH.exists() else FontProperties()
plt.rcParams["axes.unicode_minus"] = False


def setup_dirs() -> None:
    for directory in (OUTPUT, FIGURES, PDF_DIR, NOTEBOOK.parent):
        directory.mkdir(parents=True, exist_ok=True)


def load_results(results_dir: Path = RESULTS) -> tuple[dict, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.Series]:
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(results_dir / "metrics.csv", index_col=0)
    strategy = pd.read_csv(results_dir / "strategy_equity.csv", index_col=0, parse_dates=True)
    benchmark = pd.read_csv(results_dir / "benchmark_equity.csv", index_col=0, parse_dates=True).iloc[:, 0]
    robustness = pd.read_csv(results_dir / "robustness.csv")
    ic = pd.read_csv(results_dir / "factor_ic.csv", index_col=0, parse_dates=True).iloc[:, 0]
    return summary, metrics, strategy["equity"], benchmark, robustness, ic


def save_figures(
    strategy: pd.Series, benchmark: pd.Series, robustness: pd.DataFrame, ic: pd.Series,
    figures_dir: Path = FIGURES,
) -> dict[str, Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    strategy = strategy / strategy.iloc[0]
    benchmark = benchmark / benchmark.iloc[0]
    combined = pd.concat([strategy.rename("动量轮动"), benchmark.rename("全股票等权基准")], axis=1)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(combined.index, combined["动量轮动"], label="动量轮动", linewidth=1.7)
    ax.plot(combined.index, combined["全股票等权基准"], label="全股票等权基准", linewidth=1.5)
    ax.set_title("策略与基准累计净值", fontproperties=FONT, fontsize=15)
    ax.set_ylabel("净值", fontproperties=FONT)
    ax.grid(alpha=0.25)
    ax.legend(prop=FONT)
    fig.tight_layout()
    equity_path = figures_dir / "equity_curve.png"
    fig.savefig(equity_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    drawdown = strategy / strategy.cummax() - 1
    benchmark_drawdown = benchmark / benchmark.cummax() - 1
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.fill_between(drawdown.index, drawdown, 0, alpha=0.28, label="动量轮动")
    ax.plot(benchmark_drawdown.index, benchmark_drawdown, linewidth=1.0, label="基准回撤")
    ax.set_title("回撤曲线", fontproperties=FONT, fontsize=15)
    ax.set_ylabel("回撤", fontproperties=FONT)
    ax.grid(alpha=0.25)
    ax.legend(prop=FONT)
    fig.tight_layout()
    drawdown_path = figures_dir / "drawdown_curve.png"
    fig.savefig(drawdown_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    pivot = robustness.pivot(index="top_n", columns="cost_rate", values="annual_return")
    fig, ax = plt.subplots(figsize=(8, 4.7))
    im = ax.imshow(pivot.values * 100, cmap="Blues")
    ax.set_xticks(range(len(pivot.columns)), [f"{v:.1%}" for v in pivot.columns], fontproperties=FONT)
    ax.set_yticks(range(len(pivot.index)), [str(v) for v in pivot.index], fontproperties=FONT)
    ax.set_xlabel("交易成本率", fontproperties=FONT)
    ax.set_ylabel("持仓数量", fontproperties=FONT)
    ax.set_title("稳健性检验：年化收益率（%）", fontproperties=FONT, fontsize=14)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            ax.text(j, i, f"{pivot.iloc[i, j] * 100:.1f}%", ha="center", va="center", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    robustness_path = figures_dir / "robustness_heatmap.png"
    fig.savefig(robustness_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    rolling_ic = ic.rolling(63).mean()
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(ic.index, ic, alpha=0.25, linewidth=0.7, label="日度 IC")
    ax.plot(rolling_ic.index, rolling_ic, linewidth=1.5, label="63 日滚动平均 IC")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("因子预测能力：横截面 IC", fontproperties=FONT, fontsize=15)
    ax.set_ylabel("Spearman IC", fontproperties=FONT)
    ax.grid(alpha=0.25)
    ax.legend(prop=FONT)
    fig.tight_layout()
    ic_path = figures_dir / "factor_ic.png"
    fig.savefig(ic_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {"equity": equity_path, "drawdown": drawdown_path, "robustness": robustness_path, "ic": ic_path}


def write_markdown(summary: dict, metrics: pd.DataFrame, paths: dict[str, Path], output_dir: Path = OUTPUT) -> Path:
    strategy_return = metrics.loc["annual_return", "动量轮动"]
    benchmark_return = metrics.loc["annual_return", "全股票等权基准"]
    strategy_sharpe = metrics.loc["sharpe", "动量轮动"]
    benchmark_sharpe = metrics.loc["sharpe", "全股票等权基准"]
    report = f"""# 基于动量因子的个股轮动策略验证

**课程**：Introduction & Statistical Thinking  
**报告类型**：自主选题实践  
**学号**：待填写  
**姓名**：待填写  
**数据状态**：当前版本使用内置演示数据，替换 `data/prices.csv` 后可复现实证版本

## 摘要

本文围绕“过去一段时间表现较好的股票是否能够在控制波动和交易成本后获得相对优势”这一问题，构建了一个基于六个月动量和二十日年化波动率的个股轮动策略。研究流程包括数据读取、数据预处理、因子构建、因子评估、组合回测和结果分析。策略在每月信号日选取动量收益为正且收益率与波动率比值较高的股票，采用等权方式持有，并扣除换手成本。

当前运行使用固定随机种子生成的演示数据，样本覆盖 {summary['date_start']} 至 {summary['date_end']}，共 {summary['trading_days']} 个交易日和 {summary['assets']} 个资产。演示结果显示，策略年化收益为 {strategy_return:.2%}，全股票等权基准为 {benchmark_return:.2%}。策略夏普比率为 {strategy_sharpe:.2f}，基准为 {benchmark_sharpe:.2f}。因子平均 IC 为 {summary['factor_mean_ic']:.6f}，接近零，因此演示数据不支持将该因子视为有效预测因子。该版本用于展示可复现的研究流程，不构成真实市场结论。

## 一、研究问题与研究假设

研究问题是，过去六个月收益率较高且单位波动收益较高的股票，能否在月度调仓、等权配置和交易成本约束下，取得优于全股票等权基准的风险调整收益。

研究假设包括三点。第一，股票的中期相对强势具有一定延续性。第二，将动量收益除以近期波动率可以降低单纯追逐高波动股票的影响。第三，交易成本会降低策略收益，因此必须把成本纳入净收益计算。

## 二、研究依据与实操思路

动量研究的经典文献是 Jegadeesh 和 Titman 的研究，该研究考察了买入过去表现较好的股票、卖出过去表现较差股票的组合收益。本文采用其中“过去收益具有横截面信息”的研究思想，但将研究目标限定为 A 股个股的多头轮动，并加入波动率筛选、交易成本和样本外检验。

视频材料提供了“数据获取、数据预处理、因子构建、因子评估、组合回测、结果分析”的六步流程。本文将这套流程落实为可运行的 Python 脚本和 Jupyter Notebook。

## 三、数据来源与变量定义

正式实证时，数据文件应为 `data/prices.csv`。第一列为交易日期，其余列为股票代码，单元格为复权收盘价。当前演示版本使用内置生成数据，避免在没有网络行情时伪造真实市场结果。

主要变量如下。

| 变量 | 定义 |
|---|---|
| 六个月动量 | 当日价格除以 126 个交易日前价格再减一 |
| 年化波动率 | 20 日收益率标准差乘以平方根 252 |
| 因子得分 | 六个月动量除以年化波动率 |
| 选股条件 | 动量为正，按因子得分排序，选前 10 只 |
| 权重 | 选中股票等权 |
| 调仓 | 每月计算信号，下一个交易日执行 |
| 交易成本 | 换手金额的 0.2% |

## 四、分析流程与核心代码

研究代码位于 `validate_video_workflow.py` 和 `src/strategy.py`。核心流程如下。

1. 读取价格表并按日期排序。
2. 删除全空列，填充短期缺失值，剔除有效数据不足的股票。
3. 计算动量、波动率和因子得分。
4. 用当日因子得分和下一交易日收益计算横截面 Spearman IC，避免把当日收益错误地用于解释当日信号。
5. 用滞后一日的组合权重计算组合日收益，并扣除换手成本。
6. 输出策略与基准的绩效指标、样本外表现和成本敏感性结果。

## 五、结果

### 5.1 策略与基准

演示数据下，策略年化收益为 {strategy_return:.2%}，全股票等权基准为 {benchmark_return:.2%}。策略夏普比率为 {strategy_sharpe:.2f}，基准为 {benchmark_sharpe:.2f}。策略最大回撤为 {metrics.loc['max_drawdown', '动量轮动']:.2%}，基准为 {metrics.loc['max_drawdown', '全股票等权基准']:.2%}。

![累计净值](figures/equity_curve.png)

### 5.2 回撤与风险

回撤曲线用于观察策略从历史高点回落的幅度。策略的演示最大回撤小于基准，但回撤较小并不等于策略具有更高收益，仍需结合年化收益、夏普比率和样本外表现判断。

![回撤曲线](figures/drawdown_curve.png)

### 5.3 因子有效性

因子平均 IC 为 {summary['factor_mean_ic']:.6f}，ICIR 为 {summary['factor_ic_ir']:.6f}。两项指标都接近零，说明在演示数据上没有观察到稳定的下一期收益预测能力。

![因子 IC](figures/factor_ic.png)

### 5.4 稳健性检验

改变持仓数量和交易成本后，策略收益会发生变化。成本率从 0% 提高到 0.4% 时，收益明显下降，说明换手和执行成本是策略能否落地的重要条件。

![稳健性检验](figures/robustness_heatmap.png)

## 六、讨论与局限

第一，当前版本没有真实行情文件，因此所有数值结果均为演示结果。正式结论必须使用真实的复权价格和可复现的历史股票池重新运行。

第二，示例股票池是固定的 15 只股票，不能代表完整的沪深 300 历史成分股。若使用当前成分股回填过去数据，会产生生存者偏差。

第三，当前绩效函数使用简化的夏普比率，未扣除无风险利率，适合策略间相对比较。报告中应说明这一实现口径。

第四，回测仍然无法完全模拟真实成交。涨跌停、停牌、流动性、冲击成本和订单执行顺序都可能使实盘结果偏离回测。

## 七、研究结论

本文完成了一个可复现的动量轮动研究闭环。研究代码能够从价格数据出发，计算因子、检验 IC、构建组合、扣除成本，并输出样本外和稳健性结果。

在当前演示数据上，策略没有表现出相对于全股票等权基准的收益和风险调整优势，平均 IC 也接近零。因此，当前版本只能证明研究流程已经搭建完成，不能证明动量策略在真实 A 股市场中有效。下一步应替换真实行情、构造历史可得股票池，并在多个市场阶段、不同成本和不同调仓频率下重复检验。

## 参考文献与资料

1. Jegadeesh, N., & Titman, S. (1993). *Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency*. The Journal of Finance, 48(1), 65–91. https://doi.org/10.1111/j.1540-6261.1993.tb04702.x
2. 临时思考. 《量化入门指南（演示代码已上传至 Github）（Tushare 使用教程）》. https://www.bilibili.com/video/BV1o4P9zMEtF/
3. ShenzhenLime. *open_quant：量化基础框架*. https://github.com/ShenzhenLime/open_quant
4. yfinance documentation. *yfinance.download*. https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html

## 附录 A：AI 辅助说明

本项目使用 ChatGPT/Codex 进行项目盘点、代码草拟、回测脚本编写、结果解释、报告结构整理和图表生成。主要使用方式包括读取项目文件、根据课程要求整理研究问题和报告结构、生成 `validate_video_workflow.py`、生成 `download_prices.py`、生成 Jupyter Notebook 和整理 PDF 报告。

本次使用的主要提示词包括：

1. “看一下这个文件夹的内容，汇报给我。”
2. “能不能参考视频思路做一个脚本验证。”
3. “怎么找到真实数据。”
4. “这些指标怎么指导投资。”
5. “按图中要求整理上面的实操。”

AI 生成的代码和文字经过项目文件检查、Python 语法编译和演示数据运行验证。真实数据的下载、参数选择和最终结论仍需作者自行核验。

## 附录 B：复现实验

```bash
pip install -r requirements.txt
python download_prices.py
python validate_video_workflow.py
```

在没有真实行情时，可以运行 `python validate_video_workflow.py --demo` 生成演示结果。正式提交前应将报告中的数据状态、表格和结论更新为真实行情运行结果，并将 PDF 文件按“学号-姓名”命名。
"""
    path = output_dir / "term_paper_report.md"
    path.write_text(report, encoding="utf-8")
    return path


def add_text_page(pdf: PdfPages, title: str, paragraphs: list[str]) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    fig.text(0.08, 0.94, title, fontproperties=FONT, fontsize=20, weight="bold", color="#143d5d")
    y = 0.88
    for paragraph in paragraphs:
        lines = textwrap.wrap(paragraph, width=48) or [""]
        for line in lines:
            fig.text(0.09, y, line, fontproperties=FONT, fontsize=11, va="top")
            y -= 0.028
        y -= 0.018
    fig.text(0.08, 0.035, "期末报告草稿，数据状态：演示数据", fontproperties=FONT, fontsize=8, color="#666666")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def create_pdf(summary: dict, metrics: pd.DataFrame, figures: dict[str, Path], pdf_dir: Path = PDF_DIR) -> Path:
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = pdf_dir / "Term_Paper_动量轮动.pdf"
    with PdfPages(pdf_path) as pdf:
        add_text_page(
            pdf,
            "基于动量因子的个股轮动策略验证",
            [
                "课程：Introduction & Statistical Thinking",
                "报告类型：自主选题实践",
                "学号：待填写    姓名：待填写",
                "",
                "研究问题：过去六个月表现较好的股票，经过波动率筛选和交易成本扣除后，能否获得优于全股票等权基准的风险调整收益？",
                "摘要：本文将视频中的六步量化研究流程落实为 Python 实操，完成数据处理、动量因子构建、因子 IC 评估、组合回测、样本外检验和成本敏感性分析。当前版本使用固定随机种子的演示数据，真实行情替换后可以按相同流程复现。",
            ],
        )
        add_text_page(
            pdf,
            "研究设计与方法",
            [
                "研究对象是一个月度调仓的多头个股轮动策略。六个月动量定义为当日价格相对于 126 个交易日前价格的收益率，波动率使用 20 日收益率标准差年化，因子得分为动量除以波动率。只有动量为正的股票进入候选集，再选取得分最高的 10 只股票等权持有。",
                "研究流程为数据获取、数据预处理、因子构建、因子评估、组合回测和结果分析。因子评估采用当日得分与下一交易日收益的横截面 Spearman 相关系数，回测中将组合权重滞后一天执行，并按照换手金额的 0.2% 扣除交易成本。",
                "数据状态：样本区间为 2016-01-04 至 2024-12-31，共 2347 个交易日和 15 个资产。当前样本为内置演示数据，不能替代真实行情分析。",
            ],
        )
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.08, 0.94, "累计净值与回撤", fontproperties=FONT, fontsize=20, weight="bold", color="#143d5d")
        img1 = plt.imread(figures["equity"])
        img2 = plt.imread(figures["drawdown"])
        ax1 = fig.add_axes([0.08, 0.52, 0.84, 0.32])
        ax1.imshow(img1)
        ax1.axis("off")
        ax2 = fig.add_axes([0.08, 0.12, 0.84, 0.26])
        ax2.imshow(img2)
        ax2.axis("off")
        fig.text(0.08, 0.035, "图 1 与图 2：策略净值和回撤。", fontproperties=FONT, fontsize=9, color="#666666")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.08, 0.94, "结果与稳健性检验", fontproperties=FONT, fontsize=20, weight="bold", color="#143d5d")
        table = fig.add_axes([0.08, 0.67, 0.84, 0.18])
        table.axis("off")
        show = metrics.copy()
        show.index = ["年化收益", "年化波动率", "夏普比率", "最大回撤", "胜率", "非零收益日"]
        cell_text = []
        for idx, row in show.iterrows():
            if idx in ("年化收益", "年化波动率", "最大回撤", "胜率"):
                cell_text.append([f"{row.iloc[0]:.2%}", f"{row.iloc[1]:.2%}"])
            elif idx == "非零收益日":
                cell_text.append([f"{row.iloc[0]:.0f}", f"{row.iloc[1]:.0f}"])
            else:
                cell_text.append([f"{row.iloc[0]:.2f}", f"{row.iloc[1]:.2f}"])
        tbl = table.table(cellText=cell_text, rowLabels=list(show.index), colLabels=["动量轮动", "全股票等权基准"], loc="center", cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(10)
        tbl.scale(1, 1.5)
        for cell in tbl.get_celld().values():
            cell.get_text().set_fontproperties(FONT)
        img = plt.imread(figures["robustness"])
        ax = fig.add_axes([0.15, 0.18, 0.7, 0.38])
        ax.imshow(img)
        ax.axis("off")
        fig.text(0.08, 0.07, "演示数据下，增加交易成本会降低策略年化收益。", fontproperties=FONT, fontsize=10)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        add_text_page(
            pdf,
            "结论、局限与 AI 辅助说明",
            [
                f"演示数据下，动量轮动年化收益为 {metrics.loc['annual_return', '动量轮动']:.2%}，全股票等权基准为 {metrics.loc['annual_return', '全股票等权基准']:.2%}。动量轮动夏普比率为 {metrics.loc['sharpe', '动量轮动']:.2f}，低于基准的 {metrics.loc['sharpe', '全股票等权基准']:.2f}。平均 IC 接近零，因此当前结果不支持动量因子在该演示样本上有效。",
                "报告的主要局限是缺少真实行情文件，示例股票池也不是历史可得的完整指数成分股。正式提交前必须替换真实复权价格，重建历史股票池，并核对交易成本、停牌、涨跌停和流动性限制。",
                "AI 辅助说明：使用 ChatGPT/Codex 完成项目盘点、验证脚本、下载脚本、报告结构、图表和 Notebook 草稿。所有代码经过语法检查和演示数据运行，真实数据与最终结论仍由作者核验。",
                "提交前需填写学号和姓名，将 PDF 按课程要求命名，并把 Notebook、数据说明、代码、图表和结果上传到公开 Git 仓库。",
            ],
        )
    return pdf_path


def create_notebook(path: Path = NOTEBOOK) -> None:
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
    cells = [
        nbf.v4.new_markdown_cell("""# 基于动量因子的个股轮动策略验证

本 Notebook 按照数据获取、预处理、因子构建、因子评估、组合回测和结果分析六步流程运行。将真实的 `data/prices.csv` 放入项目后重新运行全部单元格。"""),
        nbf.v4.new_code_cell("""from pathlib import Path
import sys
import pandas as pd

cwd = Path.cwd().resolve()
project_root = next(folder for folder in (cwd, *cwd.parents)
                    if (folder / 'src' / 'strategy.py').is_file())
sys.path.insert(0, str(project_root))

from src.strategy import backtest, calculate_weights, performance_metrics
from validate_video_workflow import generate_demo_prices, clean_prices, factor_evaluation

prices_file = project_root / 'data' / 'prices.csv'
prices = pd.read_csv(prices_file, index_col=0, parse_dates=True) if prices_file.exists() else generate_demo_prices()
prices = clean_prices(prices)
prices.head()"""),
        nbf.v4.new_markdown_cell("## 1. 数据预处理"),
        nbf.v4.new_code_cell("""print('样本区间:', prices.index.min().date(), '至', prices.index.max().date())
print('交易日数:', len(prices), '资产数:', prices.shape[1])
prices.describe().T.head()"""),
        nbf.v4.new_markdown_cell("## 2. 因子构建"),
        nbf.v4.new_code_cell("""weights, momentum, volatility, score = calculate_weights(prices)
score.tail()"""),
        nbf.v4.new_markdown_cell("## 3. 因子评估"),
        nbf.v4.new_code_cell("""ic, ic_summary = factor_evaluation(prices, score)
ic_summary"""),
        nbf.v4.new_markdown_cell("## 4. 组合回测与基准比较"),
        nbf.v4.new_code_cell("""result, daily_weights, *_ = backtest(prices)
benchmark_return = prices.pct_change().mean(axis=1).fillna(0)
benchmark_equity = (1 + benchmark_return).cumprod()
metrics = pd.concat([
    performance_metrics(result['net_return'], result['equity']).rename('动量轮动'),
    performance_metrics(benchmark_return, benchmark_equity).rename('全股票等权基准')
], axis=1)
metrics"""),
        nbf.v4.new_markdown_cell("## 5. 可视化"),
        nbf.v4.new_code_cell("""import matplotlib.pyplot as plt

plt.figure(figsize=(12, 5))
plt.plot(result.index, result['equity'], label='动量轮动')
plt.plot(benchmark_equity.index, benchmark_equity, label='全股票等权基准')
plt.title('策略与基准累计净值')
plt.legend()
plt.grid(alpha=.3)
plt.show()

drawdown = result['equity'] / result['equity'].cummax() - 1
plt.figure(figsize=(12, 4))
plt.fill_between(drawdown.index, drawdown, 0, alpha=.3)
plt.title('策略回撤')
plt.grid(alpha=.3)
plt.show()"""),
        nbf.v4.new_markdown_cell("## 6. 样本外和稳健性检验"),
        nbf.v4.new_code_cell("""split = int(len(result) * 0.7)
oos = result.iloc[split:]
oos_equity = oos['equity'] / oos['equity'].iloc[0]
performance_metrics(oos['net_return'], oos_equity)"""),
        nbf.v4.new_markdown_cell("""## 结论模板

正式运行真实行情后，应从年化收益、夏普比率、最大回撤、平均 IC、样本外收益和成本敏感性六个方面评价策略。当前项目若使用演示数据，只能说明代码流程可运行，不能据此形成真实投资结论。"""),
    ]
    nb["cells"] = cells
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(nbf.writes(nb), encoding="utf-8")


def main() -> None:
    setup_dirs()
    summary, metrics, strategy, benchmark, robustness, ic = load_results()
    figures = save_figures(strategy, benchmark, robustness, ic)
    markdown = write_markdown(summary, metrics, figures)
    pdf = create_pdf(summary, metrics, figures)
    create_notebook()
    print(f"Markdown: {markdown}")
    print(f"PDF: {pdf}")
    print(f"Notebook: {NOTEBOOK}")


if __name__ == "__main__":
    main()
