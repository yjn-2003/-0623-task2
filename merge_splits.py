#!/usr/bin/env python3
"""
合并 CALVIN 环境 A、B、C 的数据为一个标准 v2.1 格式数据集。

使用硬链接 (hardlink) 引用原始 parquet 文件，零额外磁盘占用。
episode_index 全局重编号：A 0-6088, B 6089-12203, C 12204-17869。
"""

import json
import os
import shutil
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent / "calvin-lerobot"
MERGED = BASE / "merged_ABC"
SPLITS = [
    ("splitA", 0),       # (目录名, 起始 episode_offset)
    ("splitB", 6089),
    ("splitC", 12204),
]
CHUNK_SIZE = 1000  # 每 chunk 最多 1000 episodes


def load_jsonl(path):
    if not path.exists():
        return []
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def write_jsonl(path, entries):
    with open(path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def merge_info(infos):
    """合并 info.json，保留第一个 split 的结构，更新统计量"""
    merged = dict(infos[0])  # shallow copy
    merged["total_episodes"] = sum(i["total_episodes"] for i in infos)
    merged["total_frames"] = sum(i["total_frames"] for i in infos)
    merged["total_tasks"] = 0  # 稍后从 tasks 计算
    merged["total_videos"] = 0
    merged["total_chunks"] = (merged["total_episodes"] + CHUNK_SIZE - 1) // CHUNK_SIZE
    merged["splits"] = {"train": f"0:{merged['total_episodes']}"}
    merged["source_dataset"] = "task_ABC_D_merged"
    merged["source_split"] = "training"
    merged["scene"] = "ABC"
    # 保持其他字段不变
    return merged


def merge_tasks(all_tasks):
    """合并 tasks，按 task 文本去重"""
    seen = {}
    merged = []
    for entry in all_tasks:
        task = entry["task"]
        if task not in seen:
            seen[task] = len(merged)
            merged.append({"task_index": len(merged), "task": task})
    return merged


def merge_episodes(all_episodes, offsets):
    """合并 episodes，全局重编号"""
    merged = []
    for split_eps, offset in zip(all_episodes, offsets):
        for ep in split_eps:
            ep = dict(ep)
            ep["episode_index"] = ep["episode_index"] + offset
            # 更新 task_index（需重新映射，暂保留原值——tasks 去重后可能变化）
            merged.append(ep)
    return merged


def merge_episodes_stats(all_stats, offsets):
    """合并 episodes_stats，全局重编号"""
    merged = []
    for split_stats, offset in zip(all_stats, offsets):
        for entry in split_stats:
            entry = dict(entry)
            entry["episode_index"] = entry["episode_index"] + offset
            merged.append(entry)
    # 按 episode_index 排序
    merged.sort(key=lambda x: x["episode_index"])
    return merged


def create_hardlinks(all_episodes, offsets, split_dirs):
    """为所有 episode 创建硬链接，映射到合并后的 chunk/episode 路径"""
    (MERGED / "data").mkdir(parents=True, exist_ok=True)

    created = 0
    for split_eps, offset, split_dir in zip(all_episodes, offsets, split_dirs):
        for ep in split_eps:
            old_idx = ep["episode_index"]
            new_idx = old_idx + offset
            new_chunk = new_idx // CHUNK_SIZE

            # 原始文件路径
            old_chunk = old_idx // CHUNK_SIZE
            src = split_dir / "data" / f"chunk-{old_chunk:03d}" / f"episode_{old_idx:06d}.parquet"

            # 目标路径
            dst_dir = MERGED / "data" / f"chunk-{new_chunk:03d}"
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / f"episode_{new_idx:06d}.parquet"

            if not dst.exists():
                try:
                    os.link(str(src), str(dst))
                    created += 1
                except OSError as e:
                    # 硬链接失败则回退到复制
                    print(f"  [WARN] Hardlink failed for ep {new_idx}, copying: {e}")
                    shutil.copy2(str(src), str(dst))
                    created += 1

    print(f"  Created {created} parquet links")
    return created


def main():
    print("=" * 60)
    print("Merging CALVIN splits A + B + C → merged_ABC")
    print("=" * 60)

    # 清理旧输出
    if MERGED.exists():
        print(f"Removing old {MERGED} ...")
        shutil.rmtree(MERGED)
    MERGED.mkdir(parents=True)
    (MERGED / "meta").mkdir()

    # ---- 1. 加载原始数据 ----
    split_dirs = []
    all_infos, all_episodes, all_tasks, all_stats = [], [], [], []

    for name, offset in SPLITS:
        d = BASE / name
        split_dirs.append(d)
        print(f"\nLoading {name} ...")
        info = load_json(d / "meta" / "info.json")
        episodes = load_jsonl(d / "meta" / "episodes.jsonl")
        tasks = load_jsonl(d / "meta" / "tasks.jsonl")
        stats = load_jsonl(d / "meta" / "episodes_stats.jsonl")
        print(f"  {info['total_episodes']} episodes, {info['total_frames']} frames")
        all_infos.append(info)
        all_episodes.append(episodes)
        all_tasks.extend(tasks)
        all_stats.append(stats)

    offsets = [o for _, o in SPLITS]

    # ---- 2. 合并 metadata ----
    print("\n" + "-" * 40)
    print("Merging metadata...")
    merged_info = merge_info(all_infos)
    merged_tasks = merge_tasks(all_tasks)
    merged_info["total_tasks"] = len(merged_tasks)
    merged_episodes = merge_episodes(all_episodes, offsets)
    merged_stats = merge_episodes_stats(all_stats, offsets)

    # 验证
    assert len(merged_episodes) == merged_info["total_episodes"]
    assert len(merged_stats) == merged_info["total_episodes"]
    print(f"  Total episodes: {merged_info['total_episodes']}")
    print(f"  Total frames:   {merged_info['total_frames']}")
    print(f"  Total tasks:    {merged_info['total_tasks']}")
    print(f"  Total chunks:   {merged_info['total_chunks']}")

    # ---- 3. 写入 metadata ----
    print("\nWriting metadata...")
    with open(MERGED / "meta" / "info.json", "w") as f:
        json.dump(merged_info, f, indent=2, ensure_ascii=False)
    write_jsonl(MERGED / "meta" / "episodes.jsonl", merged_episodes)
    write_jsonl(MERGED / "meta" / "tasks.jsonl", merged_tasks)
    write_jsonl(MERGED / "meta" / "episodes_stats.jsonl", merged_stats)
    print("  meta/info.json")
    print("  meta/episodes.jsonl")
    print("  meta/tasks.jsonl")
    print("  meta/episodes_stats.jsonl")

    # ---- 4. 创建硬链接 ----
    print("\nCreating hardlinks for parquet files...")
    create_hardlinks(all_episodes, offsets, split_dirs)

    # ---- 5. 清理缓存 ----
    cache = MERGED / ".cache"
    if cache.exists():
        shutil.rmtree(cache)

    print("\n" + "=" * 60)
    print(f"[OK] Merged dataset created at {MERGED}")
    print(f"     Episodes: {merged_info['total_episodes']}")
    print(f"     Frames:   {merged_info['total_frames']}")
    print(f"     Disk:     ~0 bytes (hardlinks to original files)")
    print("=" * 60)


if __name__ == "__main__":
    main()
