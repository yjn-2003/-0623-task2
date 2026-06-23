#!/usr/bin/env python3
"""
零样本评估：在环境 D (splitD) 上评估训练好的 ACT 模型
- 计算 Action MSE / L1 Loss
- 分析 Visual Distribution Shift 影响
- 不依赖仿真环境，纯离线推理

用法:
    python eval_splitD.py [--checkpoint CHECKPOINT_DIR]
"""

import os
import sys
import json
import argparse
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader

# 强制离线模式
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["LEROBOT_VIDEO_BACKEND"] = "pyav"

# ==================== 必须在所有 lerobot import 之前 ====================
from fix_lerobot_loading import fix_lerobot_loading
fix_lerobot_loading()
# =====================================================================

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.configs.types import PolicyFeature, FeatureType, NormalizationMode

# ==================== 配置 ====================
BASE_DIR = Path(__file__).resolve().parent

# 环境 D 数据集（已修复的 splitD）
ENV_D_ROOT = BASE_DIR / "calvin-lerobot" / "splitD"
DATASET_REPO_ID = "calvin_lerobot_splitD"

# 模型路径（训练好的 checkpoint）
OUTPUT_DIR = BASE_DIR / "outputs" / "act_splitA"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints" / "last" / "pretrained_model"

BATCH_SIZE = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# =============================================


def find_latest_checkpoint(output_dir: Path) -> Path:
    """自动寻找最新的 checkpoint"""
    checkpoints_dir = output_dir / "checkpoints"
    if not checkpoints_dir.exists():
        return None

    # 尝试 last 符号链接
    last_link = checkpoints_dir / "last" / "pretrained_model"
    if (last_link / "config.json").exists():
        return last_link

    # 按数字排序找最新
    subdirs = [d for d in checkpoints_dir.iterdir() if d.is_dir() and d.name.isdigit()]
    if not subdirs:
        return None
    latest = sorted(subdirs, key=lambda d: int(d.name))[-1]
    return latest / "pretrained_model"


def collate_fn(batch):
    out = {}
    for key in batch[0].keys():
        if isinstance(batch[0][key], torch.Tensor):
            out[key] = torch.stack([item[key] for item in batch])
        else:
            out[key] = [item[key] for item in batch]
    return out


def load_policy_from_checkpoint(model_dir: Path, device: str) -> ACTPolicy:
    """手动从 checkpoint 加载 ACT 策略"""
    config_path = model_dir / "config.json"
    with open(config_path, "r") as f:
        cfg_dict = json.load(f)

    # 清理字段
    cfg_dict.pop("type", None)

    # 转换特征
    def convert_features(features_dict):
        new_dict = {}
        for key, val in features_dict.items():
            ft_type = FeatureType(val["type"])
            new_dict[key] = PolicyFeature(type=ft_type, shape=tuple(val["shape"]))
        return new_dict

    cfg_dict["input_features"] = convert_features(cfg_dict["input_features"])
    cfg_dict["output_features"] = convert_features(cfg_dict["output_features"])

    # 转换 normalization_mapping
    norm_map = {}
    for k, v in cfg_dict.get("normalization_mapping", {}).items():
        ft_key = FeatureType(k)
        norm_map[ft_key] = NormalizationMode(v)
    cfg_dict["normalization_mapping"] = norm_map

    # 创建配置和策略
    config = ACTConfig(**cfg_dict)
    config.device = device
    policy = ACTPolicy(config)

    # 加载权重
    from safetensors.torch import load_file
    weights_path = model_dir / "model.safetensors"
    if not weights_path.exists():
        raise FileNotFoundError(f"model.safetensors not found at {weights_path}")
    weights = load_file(str(weights_path))
    policy.load_state_dict(weights, strict=False)
    policy = policy.to(device)
    policy.eval()
    return policy


def compute_metrics(policy, dataset, device, batch_size):
    """计算动作预测的各项指标"""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    all_mse = []        # per-sample MSE
    all_l1 = []         # per-sample L1
    all_preds = []
    all_targets = []

    print(f"Evaluating on {len(dataset)} frames...")
    with torch.no_grad():
        for batch in tqdm(loader, desc="Eval"):
            # 数据集键名: image, wrist_image, state, actions -> action (lerobot 单数)
            images = batch["image"].to(device)
            wrist_images = batch["wrist_image"].to(device)
            state = batch["state"].to(device)
            # fix_lerobot_loading 已将 actions 重命名为 action
            true_action = batch.get("action", batch.get("actions")).to(device)

            obs_dict = {
                "image": images,
                "wrist_image": wrist_images,
                "state": state,
                # ACT 模型内部硬编码的别名
                "observation.state": state,
                "observation.images.image": images,
                "observation.images.wrist_image": wrist_images,
            }

            # 推理（用 predict_action_chunk，不是 forward——后者是训练模式需要 ground truth）
            pred_chunk = policy.predict_action_chunk(obs_dict)  # (B, chunk_size, action_dim)
            pred_action = pred_chunk[:, 0, :]  # 取第一步动作

            # 计算指标
            diff = pred_action - true_action
            mse = (diff ** 2).mean(dim=1)       # per-sample MSE
            l1 = diff.abs().mean(dim=1)          # per-sample L1

            all_mse.extend(mse.cpu().numpy())
            all_l1.extend(l1.cpu().numpy())
            all_preds.append(pred_action.cpu().numpy())
            all_targets.append(true_action.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    # 维度级别的指标
    dim_mse = np.mean((all_preds - all_targets) ** 2, axis=0)
    dim_l1 = np.mean(np.abs(all_preds - all_targets), axis=0)

    metrics = {
        "mse_mean": float(np.mean(all_mse)),
        "mse_std": float(np.std(all_mse)),
        "l1_mean": float(np.mean(all_l1)),
        "l1_std": float(np.std(all_l1)),
        "dim_mse": dim_mse.tolist(),
        "dim_l1": dim_l1.tolist(),
        "n_samples": len(all_mse),
    }
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Zero-shot eval on Environment D")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint directory (default: auto-find)")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", type=str, default=DEVICE)
    args = parser.parse_args()

    # 确定 checkpoint
    if args.checkpoint:
        model_path = Path(args.checkpoint)
    else:
        model_path = find_latest_checkpoint(OUTPUT_DIR)
        if model_path is None:
            model_path = CHECKPOINT_DIR

    if not model_path.exists() or not (model_path / "config.json").exists():
        print(f"[ERROR] Checkpoint not found at: {model_path}")
        print(f"  Please train first (run train_splitA.py) or specify --checkpoint")
        sys.exit(1)

    print("=" * 60)
    print("Zero-Shot Evaluation: ACT on Environment D")
    print(f"  Checkpoint: {model_path}")
    print(f"  Dataset:    {ENV_D_ROOT}")
    print(f"  Device:     {args.device}")
    print("=" * 60)

    # 加载数据集
    if not ENV_D_ROOT.exists():
        print(f"[ERROR] Dataset not found: {ENV_D_ROOT}")
        sys.exit(1)

    print("\nLoading Environment D dataset...")
    dataset = LeRobotDataset(
        DATASET_REPO_ID,
        root=str(ENV_D_ROOT),
        image_transforms=None,
    )
    print(f"  Frames: {len(dataset)}")
    print(f"  Episodes: {dataset.meta.total_episodes}")

    # 加载模型
    print(f"\nLoading model from {model_path}...")
    policy = load_policy_from_checkpoint(model_path, args.device)
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"  Parameters: {n_params:,}")
    print(f"  Config n_action_steps: {policy.config.n_action_steps}")
    print(f"  Config n_obs_steps: {policy.config.n_obs_steps}")

    # 计算指标
    print()
    metrics = compute_metrics(policy, dataset, args.device, args.batch_size)

    # 打印结果
    print("\n" + "=" * 60)
    print("Evaluation Results (Environment D - Zero Shot)")
    print("=" * 60)
    print(f"  Samples:     {metrics['n_samples']}")
    print(f"  Avg MSE:     {metrics['mse_mean']:.6f} +/- {metrics['mse_std']:.6f}")
    print(f"  Avg L1:      {metrics['l1_mean']:.6f} +/- {metrics['l1_std']:.6f}")
    print(f"  Per-dim MSE: {[f'{v:.4f}' for v in metrics['dim_mse']]}")
    print(f"  Per-dim L1:  {[f'{v:.4f}' for v in metrics['dim_l1']]}")

    # 保存结果
    results_path = BASE_DIR / "eval_results_splitD.json"
    results = {
        "checkpoint": str(model_path),
        "dataset": str(ENV_D_ROOT),
        "device": args.device,
        "metrics": metrics,
    }
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {results_path}")

    # 同时保存可读文本
    txt_path = BASE_DIR / "eval_results_splitD.txt"
    with open(txt_path, "w") as f:
        f.write(f"Model: {model_path}\n")
        f.write(f"Dataset: {ENV_D_ROOT}\n")
        f.write(f"Device: {args.device}\n")
        f.write(f"Samples: {metrics['n_samples']}\n")
        f.write(f"Avg MSE: {metrics['mse_mean']:.6f} +/- {metrics['mse_std']:.6f}\n")
        f.write(f"Avg L1: {metrics['l1_mean']:.6f} +/- {metrics['l1_std']:.6f}\n")
        f.write(f"Per-dim MSE: {metrics['dim_mse']}\n")
        f.write(f"Per-dim L1: {metrics['dim_l1']}\n")
    print(f"Text report saved to: {txt_path}")

    # WandB logging (optional)
    try:
        import wandb
        wandb.init(project="calvin_act", name="eval_splitD_zero_shot", config={
            "checkpoint": str(model_path),
            "dataset": str(ENV_D_ROOT),
            "batch_size": args.batch_size,
        })
        wandb.log({
            "eval_splitD/mse_mean": metrics['mse_mean'],
            "eval_splitD/mse_std": metrics['mse_std'],
            "eval_splitD/l1_mean": metrics['l1_mean'],
            "eval_splitD/l1_std": metrics['l1_std'],
        })
        for i, (m, l) in enumerate(zip(metrics['dim_mse'], metrics['dim_l1'])):
            wandb.log({f"eval_splitD/dim_{i}_mse": m, f"eval_splitD/dim_{i}_l1": l})
        wandb.finish()
        print("WandB logged successfully.")
    except ImportError:
        pass

    print("\n[OK] Evaluation complete!")


if __name__ == "__main__":
    main()
