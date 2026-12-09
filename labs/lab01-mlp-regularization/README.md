# Lab 1 神经网络训练与正则化

第 2 周。训练一个多层感知机（MLP）做手写数字分类，观察 dropout 对训练曲线与评估结果的影响。

## 数据与对照设置

使用 scikit-learn 随包提供的 Digits 数据集。1,797 张 8×8 灰度图分为 10 类，像素值除以 16 归一化。按类别分层划分训练集 1,257 张、验证集 270 张和测试集 270 张。[Digits 数据集说明](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

- MLP 隐藏层宽度为 128、64，使用 ReLU、交叉熵和 Adam。两种设置共享初始权重与批次顺序，两个隐藏层后的 dropout 概率分别设为 0 和 0.35。
- 参考运行使用 seed 0、60 轮、批大小 64 和学习率 0.001，在单线程 CPU 上执行。训练集及验证集曲线均在评价模式下计算，dropout 在该模式下关闭。
- 各模型按最低验证交叉熵选择轮次，损失相同则取较早一轮。选择完成后用保留的测试集评估一次。

## 运行

按[仓库首页](../../README.md)安装依赖后，从仓库根目录运行。省略 `--output-dir` 时，每次运行会创建单独的结果目录。

    python labs/lab01-mlp-regularization/train.py --seed 0 --epochs 60 --dropout 0.35

如果需要指定新目录，可追加 `--output-dir runs/lab01/reproduction-seed0`。结果中 `metrics.csv` 保存两种设置各 60 轮的训练与验证指标，`summary.json` 保存数据划分、配置、环境和所选模型成绩，`learning-curves.png` 用于对照两组学习曲线。

## 参考结果

2026 年 12 月 9 日在 macOS arm64 CPU 上完成。所附运行使用 Python 3.12.14 和 PyTorch 2.15.0。同环境独立复跑一次后，120 条逐轮指标及两个模型的汇总成绩逐项一致。

| 设置 | 所选轮次 | 训练准确率 | 验证准确率 | 验证交叉熵 | 测试准确率 | 测试交叉熵 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 无 dropout | 60 | 99.84% | 98.15% | 0.06485 | 97.41%（263/270） | 0.10977 |
| dropout 0.35 | 60 | 99.60% | 97.78% | 0.06237 | 97.41%（263/270） | 0.08141 |

本次固定划分下，两种设置的测试准确率相同。启用 dropout 后，测试交叉熵降至 0.08141，验证集少正确分类 1 张。可以结合曲线比较损失与准确率的变化，再用多个随机种子检查这一现象是否稳定。

[逐轮指标 CSV](results/reference-seed0/metrics.csv) · [实验配置与结果 JSON](results/reference-seed0/summary.json)

![训练集与验证集的交叉熵和准确率曲线](results/reference-seed0/learning-curves.png)
