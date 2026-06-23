# 深度学习与空间智能 — 期末作业：基于 LeRobot 的 ACT 策略跨环境泛化

本项目基于 [LeRobot](https://github.com/huggingface/lerobot) 框架中的 ACT (Action Chunking Transformer) 算法，在 CALVIN 数据集上训练视觉-动作策略模型，并研究跨环境泛化能力。

## 项目结构

```
├── train_splitA.py          # 基础训练：仅环境 A 训练 ACT
├── train_splitABC.py        # 多环境联合训练：A+B+C 混合训练 ACT
├── eval_splitD.py           # 零样本评测：在环境 D 上评估模型
├── fix_lerobot_loading.py   # 数据加载兼容性补丁（v2.1 格式 + 键名映射 + 性能优化）
├── fix_dataset_stats.py     # 修复 episodes_stats.jsonl 缺失 count 字段
├── merge_splits.py          # 合并 splitA/B/C 为统一数据集（硬链接，零额外磁盘）
├── requirements.txt         # Python 依赖
├── SplitA数据/              # 环境 A 训练日志 & 评测结果
│   ├── wandb_history_data_A.csv
│   ├── A_eval_results_splitD.txt
│   └── ...
├── SplitABC数据/            # 多环境联合训练日志 & 评测结果
│   ├── wandb_history_data_ABC.csv
│   ├── ABC_eval_results_splitD.txt
│   └── ...
└── README.md
```

> **注意**：数据集（CALVIN parquet 文件 ~40GB）和模型权重（~336MB）因体积过大未包含在仓库中。

## 环境配置

### 依赖安装

```bash
pip install -r requirements.txt
```

### 核心依赖

| 包 | 版本 |
|---|---|
| lerobot | 0.3.3 |
| torch | 2.12.0+cu130 |
| torchvision | 0.27.0 |
| datasets (HuggingFace) | 3.6.0 |
| transformers | 5.9.0 |
| numpy | 2.2.6 |
| safetensors | 0.8.0 |
| Pillow | 11.1.0 |
| jsonlines | — |
| wandb | 0.24.2 |
| tqdm | 4.67.3 |

### 环境变量

```bash
# 离线模式（数据集在本地）
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LEROBOT_VIDEO_BACKEND=pyav

# FFmpeg（Windows 需添加到 PATH）
export PATH="/path/to/ffmpeg/bin:$PATH"
```

## 数据集准备

原始 CALVIN 数据集分为四个环境（A/B/C/D），以 LeRobot v2.1 格式存储：

```
calvin-lerobot/
├── splitA/    # 6,089 episodes, 366,693 frames
├── splitB/    # 6,115 episodes, 367,096 frames
├── splitC/    # 5,666 episodes, 337,954 frames
├── splitD/    # 5,124 episodes, 308,918 frames (仅用于评测)
└── merged_ABC/  # 由 merge_splits.py 生成，A+B+C 合并 (17,870 episodes)
```

**步骤 1：修复数据集统计信息（首次使用必须）**
```bash
python fix_dataset_stats.py
```

**步骤 2：创建多环境合并数据集**
```bash
python merge_splits.py
# 输出: calvin-lerobot/merged_ABC/
```

## 训练

### 基础策略训练（仅环境 A）

```bash
python train_splitA.py
```

### 多环境联合训练（环境 A+B+C）

```bash
python train_splitABC.py
```

两个训练脚本会自动：
- 应用 `fix_lerobot_loading` 兼容性补丁
- 检测已有 checkpoint 并自动续传
- 同步日志到 WandB

## 评测

在环境 D 上零样本评估动作预测误差：

```bash
python eval_splitD.py                          # 默认 checkpoint
python eval_splitD.py --checkpoint <路径>       # 指定 checkpoint
```

## 模型权重

训练好的模型权重（safetensors 格式）在 Google Drive 下载。

## 已知问题与解决方案

1. **数据集 v2.1 格式兼容性** → `fix_lerobot_loading.py` 提供 8 个补丁（图像解码、键名映射、stats 修复、性能优化）