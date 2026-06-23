#!/usr/bin/env python3
"""
多环境联合训练：在 A+B+C 混合数据集上训练 ACT 策略
与 train_splitA.py 相同的网络架构、超参数、步数，确保公平对比。
"""

import os
import sys
import shutil
from pathlib import Path

# ==================== 必须在所有 lerobot import 之前 ====================
from fix_lerobot_loading import fix_lerobot_loading
fix_lerobot_loading()
# =====================================================================

# ==================== 配置区域 ====================
BASE_DIR = Path(__file__).resolve().parent

# 合并后的 A+B+C 数据集（由 merge_splits.py 生成）
ENV_ROOT = BASE_DIR / "calvin-lerobot" / "merged_ABC"
DATASET_REPO_ID = "calvin_lerobot_merged_ABC"

# FFmpeg 路径
FFMPEG_BIN = BASE_DIR / "ffmpeg-8.1.1-full_build-shared" / "bin"

# 输出目录
OUTPUT_DIR = BASE_DIR / "outputs" / "act_splitABC"

# 训练参数（与 splitA 完全一致，公平对比）
TOTAL_STEPS = 12000
BATCH_SIZE = 32
SAVE_FREQ = 500
LOG_FREQ = 100

# WandB 配置
WANDB_PROJECT = "calvin_act"
WANDB_ENABLE = True
# =================================================


def main():
    # 检查数据集
    info_path = ENV_ROOT / "meta" / "info.json"
    if not info_path.exists():
        print(f"[ERROR] info.json not found: {info_path}")
        print("Please run merge_splits.py first to create the merged dataset.")
        sys.exit(1)

    # 设置环境变量
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["LEROBOT_VIDEO_BACKEND"] = "pyav"

    # 添加 FFmpeg 到 PATH
    if FFMPEG_BIN.exists():
        os.environ["PATH"] = str(FFMPEG_BIN) + os.pathsep + os.environ.get("PATH", "")

    # 清理或保留旧输出
    has_checkpoint = (OUTPUT_DIR / "checkpoints" / "last").exists()
    resume = False

    if OUTPUT_DIR.exists():
        if has_checkpoint:
            print(f"Output dir {OUTPUT_DIR} exists (with checkpoint). Resuming.")
            resume = True
        else:
            print(f"Output dir {OUTPUT_DIR} exists (no checkpoint). Auto-deleting for fresh start.")
            shutil.rmtree(OUTPUT_DIR)
            resume = False

    # 设置命令行参数
    sys.argv = [
        "lerobot_train",
        f"--dataset.repo_id={DATASET_REPO_ID}",
        f"--dataset.root={ENV_ROOT}",
        "--dataset.video_backend=pyav",
        "--policy.type=act",
        "--policy.n_action_steps=20",
        "--policy.n_obs_steps=1",
        "--policy.dim_model=512",
        "--policy.n_heads=8",
        "--policy.n_encoder_layers=4",
        "--policy.n_decoder_layers=7",
        "--policy.dropout=0.1",
        "--policy.push_to_hub=false",
        f"--resume={str(resume).lower()}",
        f"--batch_size={BATCH_SIZE}",
        f"--steps={TOTAL_STEPS}",
        f"--output_dir={OUTPUT_DIR}",
        "--save_checkpoint=true",
        f"--save_freq={SAVE_FREQ}",
        f"--log_freq={LOG_FREQ}",
        f"--wandb.enable={str(WANDB_ENABLE).lower()}",
        f"--wandb.project={WANDB_PROJECT}",
        "--num_workers=0",
    ]

    if resume:
        config_path = OUTPUT_DIR / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
        if config_path.exists():
            sys.argv.insert(1, f"--config_path={config_path}")
        else:
            print(f"[WARN] train_config.json not found at {config_path}, resume may fail")

    print("=" * 60)
    print("Training ACT on Environments A+B+C (merged)")
    print(f"  Dataset: {ENV_ROOT}")
    print(f"  Output:  {OUTPUT_DIR}")
    print(f"  Steps:   {TOTAL_STEPS} (same as splitA for fair comparison)")
    print("=" * 60)

    from lerobot.scripts.train import main as train_main
    train_main()

    print("\n[OK] Training completed!")
    print(f"Checkpoint saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
