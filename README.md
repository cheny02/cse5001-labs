# CSE5001 高级人工智能课程实验

南方科技大学计算机科学与工程系研究生课程《高级人工智能》的实验代码与期末项目目录。

## 快速开始

在仓库根目录使用 Python 3.12。Lab 1 使用 CPU，手写数字样本由 scikit-learn 随包提供。

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python labs/lab01-mlp-regularization/train.py --seed 0

在 Windows 上可用 `py -3.12 -m venv .venv` 创建环境，再用 `.\.venv\Scripts\python.exe` 执行后两条命令。所附参考结果在 macOS arm64 和 Python 3.12.14 上生成。使用 Linux CPU 环境时，可先按官方安装页选择与 `requirements.txt` 版本一致的 PyTorch CPU wheel，再安装其余依赖。[PyTorch 安装说明](https://pytorch.org/get-started/locally/)

每次运行会在 `runs/lab01/` 下生成 `metrics.csv`、`summary.json` 和 `learning-curves.png`。已归档 [Lab 1 运行与结果说明](labs/lab01-mlp-regularization/README.md)、[逐轮指标](labs/lab01-mlp-regularization/results/reference-seed0/metrics.csv)和[参考结果](labs/lab01-mlp-regularization/results/reference-seed0/summary.json)。

## 实验安排

| 实验 | 周次 | 当前进展 |
| --- | --- | --- |
| [Lab 1 神经网络训练与正则化](labs/lab01-mlp-regularization/) | 第 2 周 | 代码、说明与参考结果 |
| [Lab 2 卷积神经网络](labs/lab02-cnn/) | 第 3 周 | 目录已预留 |
| [Lab 3 Transformer 核心模块复现](labs/lab03-transformer/) | 第 5 周 | 目录已预留 |
| [Lab 4 提示工程与检索增强生成](labs/lab04-prompt-rag/) | 第 8 至 9 周 | 目录已预留 |
| [Lab 5 KV 缓存与推理效率](labs/lab05-kv-cache/) | 第 10 周 | 目录已预留 |
| [Lab 6 LoRA 微调](labs/lab06-lora/) | 第 12 至 13 周 | 目录已预留 |
| [期末项目 垂直领域大模型 LoRA 微调实战](project/lora-finetuning/) | 第 11 周选题，第 16 周答辩 | 目录已预留 |

后续实验沿用独立目录组织，目录内的 README 说明实验任务、运行命令、数据来源与评价指标，参考结果随对应实验归档。
