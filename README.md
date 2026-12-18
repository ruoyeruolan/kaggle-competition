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
```

### Santa 2026 · 验证已有解答

将比赛压缩包解压到 `santa-2026/data/raw/`，确保其中包含 `puzzles.csv`。从仓库根目录运行以下命令，无需编译 Rust。

```bash
uv venv --python 3.12.14 .venv
uv pip sync --python .venv/bin/python requirements.lock
cd santa-2026
../.venv/bin/python -I src/validate.py data/raw/puzzles.csv subs/best.csv
```

预期输出为 `VALID score 144155`。要生成新的解答，可从 [Python 贪心基线](santa-2026/src/greedy.py) 开始，再用 [合并脚本](santa-2026/src/merge_best.py) 逐题选出最短的有效程序。批量求解需要设置内存限制，详见[运行与编译说明](santa-2026/CLAUDE.md#environment-and-commands)。

### Novartis · 训练并检查风险排序

将比赛数据解压到 `novartis-breast-cancer/data/`，确保其中包含 `train.csv`、`test.csv` 和相应子目录。从仓库根目录运行以下命令。

```bash
cd novartis-breast-cancer
uv venv --python 3.12.14 .venv
uv pip sync --python .venv/bin/python requirements.lock
.venv/bin/python train.py
.venv/bin/python check.py
```

模型使用治疗第 99 天及以前的记录预测后续进展风险。检查脚本会验证特征、评分逻辑和提交文件。正式提交需在 Kaggle 运行 Notebook。可在[版本归档](novartis-breast-cancer/versions/)中对比 V1 至 V4 的方案与验证结果。

## Python 环境与版本管理

四个环境均使用 Python 3.12.14。锁文件由 `uv pip freeze` 导出，包含直接依赖和间接依赖的精确版本。各环境独立安装，尤其是 V4 和 TabPFN 使用不同的 NumPy 与 scikit-learn 版本。

| 用途 | 环境路径 | 锁文件 |
| --- | --- | --- |
| Santa 2026 与 Kaggle CLI | `.venv` | [requirements.lock](requirements.lock) |
| Novartis 当前基准 V3 | `novartis-breast-cancer/.venv` | [requirements.lock](novartis-breast-cancer/requirements.lock) |
| Novartis V4 生存分析 | `novartis-breast-cancer/versions/V4/.venv` | [requirements.lock](novartis-breast-cancer/versions/V4/requirements.lock) |
| V4 可选 TabPFN 实验，含 CUDA 依赖 | `novartis-breast-cancer/versions/V4/.venv/tab` | [tab-requirements.lock](novartis-breast-cancer/versions/V4/tab-requirements.lock) |

更新依赖后，在对应目录执行 `uv pip check --python .venv/bin/python`，再用 `uv pip freeze --python .venv/bin/python > requirements.lock` 更新快照并提交差异。TabPFN 使用 `.venv/tab/bin/python` 和 `tab-requirements.lock`。

仓库不包含原始比赛数据、虚拟环境、构建产物、Novartis 的 `outputs/` 或 V4 离线依赖包。部分历史文档与校验清单引用了这些本地文件。
