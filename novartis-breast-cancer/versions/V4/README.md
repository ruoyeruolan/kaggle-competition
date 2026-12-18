# V4 生存模型对照实验

公开榜目标保持 0.71+。本轮只使用本地数据做模型选择，V1、V2 和 V3 保持原样。仅用于竞赛研究。

## 模型和验证

* 在每个外层训练折内，新建三个分层内折。分别训练 V3、随机生存森林、离散时间模型，得到内层折外预测。用带正则化的 Cox 部分似然学习和为 1 的非负权重。用完整外层训练折重训基模型，在从未进入内层的外层验证折上评分。外层共 3 次五折。另保留固定权重 70%、15%、15% 对照。
* 森林使用 80 棵树，最小叶节点 22 人。离散时间模型按治疗开始后第 99 至 2555 天划分 9 个区间。每位患者仅贡献已完整观察的无事件区间及出现进展的区间。区间内删失的尾段丢弃。用逻辑回归估计区间风险，按生存概率曲线计算限制平均生存时间，取负值作为风险。
* 可选实验 Built with TabPFN by Prior Labs。使用 [TabPFN-v2 分类权重](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) 和 [对应许可](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt)。三个分类器分别估计第 365、730、1095 天前已发生进展的风险。在各自训练折中排除该时间点前被删失的患者。这种简化可能引入选择偏差。三路百分位取平均，再以预设的 20% 与嵌套融合结果混合，用作额外对照。TabPFN 使用独立 CUDA 环境，仅读取本地文件，不包含在 V4 Notebook 内。
* 分组比较沿用 V3 的 15 个人群，每组整组排除后在其余患者上训练两个种子。各组存在重叠且曾用于探索，不是独立外部验证。缺失测试沿用 V3 的 9 个场景，仅修改临时副本中的验证输入。所有训练患者均来自观察性研究。

## 本地复现

从项目根目录运行。V4 与 V3 的 scikit-learn 版本不同，使用独立环境。仅加载本地可信的模型文件。

```bash
v=versions/V4
uv venv --python 3.12 "$v/.venv"
uv pip install --python "$v/.venv/bin/python" -r "$v/requirements.txt"
for script in train validate stress check; do
  "$v/.venv/bin/python" "$v/$script.py"
done
```

已有环境时直接执行脚本即可。validate.py 会生成附加实验使用的特征表与分组文件。以下可选实验需要 CUDA 和单独的依赖，下载的权重会在运行前校验 SHA-256。

```bash
v=versions/V4
uv venv --python 3.12 "$v/.venv/tab"
uv pip install --python "$v/.venv/tab/bin/python" -r "$v/tab-requirements.txt"
curl -fLsS 'https://huggingface.co/Prior-Labs/TabPFN-v2-clf/resolve/275f19d2add9c2c0de38f9ebaded3856599fa2e7/tabpfn-v2-classifier.ckpt' -o "$v/.venv/tabpfn-v2-classifier.ckpt"
"$v/.venv/tab/bin/python" "$v/tabular.py"
HOLDOUT=1 "$v/.venv/tab/bin/python" "$v/tabular.py"
"$v/.venv/bin/python" "$v/compare.py"
```

## Kaggle 断网环境

仅将 v4_offline.zip 作为独立依赖数据集解压挂载，另挂载官方比赛数据。在全新内核中运行 novartis_v4.ipynb。压缩包仅包含 Python 软件包，未包含比赛数据。依赖包覆盖 Linux x86-64 的 Python 3.11、3.12 和 3.13，实际仅在本地 Python 3.12 测试，还依赖镜像预装的 NumPy 2、SciPy、pandas、CatBoost。Notebook 首个单元格会校验并加载匹配的 wheel。修改 train.py 后可运行 notebook.py 重建，需保留 outputs/wheels/。outputs/ 中有患者级数据和本地诊断文件，勿作为附件上传。

## 结果与取舍

| 方案 | 合并折外 C-index | 15 组宏平均 |
|---|---:|---:|
| V3 | 0.64877 | 0.62509 |
| V4 嵌套融合 | 0.64885 | 0.62348 |
| TabPFN 多时间点 | 0.64379 | 0.61949 |
| V4 加 20% TabPFN | 0.64908 | 0.62450 |

V4 三路平均权重分别为 V3 75.59%、森林 3.64%、离散时间 20.77%。单独森林 0.63233，单独离散时间 0.64616，固定权重对照 0.64868。V4 在 9 个缺失场景中有 6 个提高，涉及治疗史的 3 个场景下降。固定折外预测，按患者配对重采样 2000 次，V4 相对 V3 增量的 95% 百分位区间为 [−0.00192, 0.00225]，加入 TabPFN 后相对 V3 为 [−0.00202, 0.00289]。这些区间未计入重训和方案选择的不确定性。

保留 V3 作本地跨组基准，V4 为实验版本。V1 仍是唯一提交版本，公开榜 0.69。本轮没有提交，无法确认新的公开榜分数。详见 outputs/comparison.csv、outputs/comparison_groups.csv、outputs/stress.csv 及 outputs/folds.csv。
