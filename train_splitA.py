#!/usr/bin/env python3
"""
训练环境 A 的 ACT 策略
直接调用 lerobot 训练代码（修复补丁已自动应用）
"""

import os
import sys
import shutil
from pathlib import Path

# ==================== 必须在所有 lerobot import 之前 ====================
# 应用数据集加载修复补丁
from fix_lerobot_loading import fix_lerobot_loading
fix_lerobot_loading()
# =====================================================================

# ==================== 配置区域 ====================
BASE_DIR = Path(__file__).resolve().parent

# 环境 A 数据集
ENV_A_ROOT = BASE_DIR / "calvin-lerobot" / "splitA"

# FFmpeg 路径
FFMPEG_BIN = BASE_DIR / "ffmpeg-8.1.1-full_build-shared" / "bin"

# 输出目录
OUTPUT_DIR = BASE_DIR / "outputs" / "act_splitA"

# 训练参数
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
    info_path = ENV_A_ROOT / "meta" / "info.json"
    if not info_path.exists():
        print(f"[ERROR] info.json not found: {info_path}")
        print("Please ensure calvin-lerobot/splitA exists and has been fixed.")
        sys.exit(1)

    # 设置环境变量（必须在 import lerobot 之前）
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

    # 设置命令行参数（lerobot 的 train 使用 draccus 解析 sys.argv）
    sys.argv = [
        "lerobot_train",
        f"--dataset.repo_id=calvin_lerobot_splitA",
        f"--dataset.root={ENV_A_ROOT}",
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
        # Windows 下必须设为 0（避免 multiprocessing pickle 问题）
        "--num_workers=0",
    ]

    if resume:
        config_path = OUTPUT_DIR / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
        if config_path.exists():
            sys.argv.insert(1, f"--config_path={config_path}")
        else:
            print(f"[WARN] train_config.json not found at {config_path}, resume may fail")

    print("=" * 60)
    print("Training ACT on Environment A")
    print(f"  Dataset: {ENV_A_ROOT}")
    print(f"  Output:  {OUTPUT_DIR}")
    print(f"  Steps:   {TOTAL_STEPS}")
    print("=" * 60)

    # 直接调用 lerobot 官方训练入口
    from lerobot.scripts.train import main as train_main
    train_main()

    print("\n[OK] Training completed!")
    print(f"Checkpoint saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
