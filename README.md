# Kaggle Competition

这里记录两个 Kaggle 竞赛从基线到最终候选方案的实验过程。Novartis 关注如何验证患者风险排序，Santa 2026 关注如何用更少的指令解出每道题。

| 竞赛 | 解法与代码 | 已验证结果 |
| --- | --- | --- |
| [Novartis](https://www.kaggle.com/competitions/novartis-breastcancer) | [Python 训练与验证](novartis-breast-cancer/README.md) · [Kaggle Notebook](novartis-breast-cancer/novartis.ipynb) | V3 [公开榜分数](novartis-breast-cancer/versions/V3/cloud/score.json) 为 0.70，越高越好 |
| [Santa 2026](https://www.kaggle.com/competitions/santa-2026) | [Python 求解器](santa-2026/src/) · [Rust 搜索算法](santa-2026/rust/) · [设计笔记](santa-2026/notes/) | [best.csv](santa-2026/subs/best.csv) 本地验证通过，共 144,155 条指令，越少越好 |

## 快速开始

以下命令在 Linux 下使用 Git 和 uv。请先在 Kaggle 接受对应比赛规则并下载数据。两个项目可独立运行。

```bash
git clone https://github.com/ruoyeruolan/kaggle-competition.git
cd kaggle-competition
uv sync --locked
```

### Santa 2026 · 验证已有解答

将比赛压缩包解压到 `santa-2026/data/raw/`，确保其中包含 `puzzles.csv`。从仓库根目录运行以下命令，无需编译 Rust。

```bash
cd santa-2026
uv run --locked python -I src/validate.py data/raw/puzzles.csv subs/best.csv
```

预期输出为 `VALID score 144155`。要生成新的解答，可从 [Python 贪心基线](santa-2026/src/greedy.py) 开始，再用 [合并脚本](santa-2026/src/merge_best.py) 逐题选出最短的有效程序。批量求解需要设置内存限制，详见[运行与编译说明](santa-2026/CLAUDE.md#environment-and-commands)。

### Novartis · 训练并检查风险排序

将比赛数据解压到 `novartis-breast-cancer/data/`，确保其中包含 `train.csv`、`test.csv` 和相应子目录。从仓库根目录运行以下命令。

```bash
cd novartis-breast-cancer
uv run --locked python train.py
uv run --locked python check.py
```

模型使用治疗第 99 天及以前的记录预测后续进展风险。检查脚本会验证特征、评分逻辑和提交文件。正式提交需在 Kaggle 运行 Notebook。可在[版本归档](novartis-breast-cancer/versions/)中对比 V1 至 V4 的方案与验证结果。

## Python 环境与版本管理

Santa 2026 和 Novartis V3 共用仓库根目录的 `.venv`。首次运行 `uv sync --locked` 时，uv 根据 [.python-version](.python-version) 选择 Python 3.12.14，按 [uv.lock](uv.lock) 安装依赖。在任一任务目录中使用 `uv run --locked python`，uv 会向上查找仓库的 [pyproject.toml](pyproject.toml)。编辑器也请选用仓库根目录的 `.venv/bin/python`。

在仓库根目录用 `uv add 包名` 添加依赖，用 `uv remove 包名` 移除依赖。将 `pyproject.toml` 和 `uv.lock` 一起提交。拉取其他人的更新后，执行 `uv sync --locked` 同步环境。

[Novartis V4](novartis-breast-cancer/versions/V4/README.md#本地复现) 是历史实验。V3 使用 scikit-learn 1.10.0，V4 的生存森林依赖 1.9.1，可选 TabPFN 实验使用 1.6.1。复现 V4 时请在 `novartis-breast-cancer/` 下按归档说明创建隔离环境，避免覆盖共享环境。

仓库不包含原始比赛数据、虚拟环境、构建产物、Novartis 的 `outputs/` 或 V4 离线依赖包。部分历史文档与校验清单引用了这些本地文件。
