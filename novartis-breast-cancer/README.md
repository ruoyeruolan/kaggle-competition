# Novartis 乳腺癌进展风险预测

用治疗第 99 天及之前的病史和随访记录预测后续进展风险。分数越高，表示模型认为患者在同一研究人群中越可能提前进展。输出是相对排名，无法解释为某个时间点的发病概率。仅用于竞赛研究。

## 当前基准为 V3

根目录的训练脚本、模型、验证脚本和 Notebook 使用 [V3](versions/V3/README.md)。[Kaggle 提交 60050932](versions/V3/cloud/score.json) 的公开榜分数为 **0.70**。V4 公开榜同分，V3 在 15 组留出验证上的平均 C-index 更高，后续实验以 V3 为对照。目标仍为 0.71+。

[基准折外预测](versions/V3/outputs/oof.csv) 和 [分组对比](versions/V4/outputs/groups.csv) 保留在版本归档中。根目录重新训练只写入 `outputs/`。

## 在 Kaggle 运行

从比赛页面新建 Notebook，导入 `novartis.ipynb`，确认已挂载官方比赛数据，关闭 Internet，选择 CPU，保存并运行全部单元格。成功后通过比赛页面提交 Notebook 版本。它会在隐藏测试集上重新训练和预测，写出 `/kaggle/working/submission.csv`。本地 CSV 只有 6 名合成患者，仅用于格式检查。

## 本地复现

本任务与 Santa 2026 共用仓库根目录的 Python 3.12.14 环境。将比赛文件解压到 `novartis-breast-cancer/data/`，从仓库根目录运行以下命令。

```bash
uv sync --locked
cd novartis-breast-cancer
uv run --locked python train.py
uv run --locked python check.py
```

修改 train.py 后运行 `uv run --locked python notebook.py` 同步生成 Notebook。check.py 会验证样本和预测格式、评分边界条件及模型重载结果。共享环境已安装 lifelines，检查脚本会逐项核对 C-index。

## 方法与结果

按 PROGRESS 分层，随机种子为 42、137、2027，每轮五折。用第 99 天起算的剩余时间和删失标记建模。病史、转移、既往治疗距今时间、体能、体重、问卷等组成临床特征集。宽表模型还纳入筛选后的用药和不良事件编码等。仅用训练折估计低频筛选、截尾、中位数和标准化参数。排除患者 ID、研究类型和临床试验中固定缺失的两个心电图字段。

每折在每种研究类型内部独立计算风险百分位，再加权并对各折模型取平均。验证时每位患者只使用未见过该患者的三组模型，测试时使用全部十五组。

| 组成 | 常规权重 |
|---|---:|
| V2 四模型组合（临床 Cox、宽表 Cox、成对排序、CatBoost Cox） | 70% |
| 加入疗程特征的 CatBoost Cox | 20% |
| 按年龄和治疗方案平衡的成对排序 | 10% |

若某个研究人群完全缺少既往药物记录或主要随访信息，使用相应的备用 Cox 模型与常规组合等权融合。合并折外 C-index 为 **0.64877**。训练患者均来自观察性研究，无法在本地直接评估临床试验人群。

本地 outputs/ 包含 models.joblib（15 组模型和预处理参数）、folds.csv（逐折指标）、oof.csv（逐患者折外排名）及 submission.csv。仅加载自己训练的可信 joblib 文件。数据与本地输出均已加入 Git 忽略列表。
