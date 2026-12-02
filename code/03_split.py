"""待办第 7 步：按商品 ID 分组划分 train/val/test。

做什么：同一个商品的所有图片整组进同一个集合，杜绝数据泄漏。
产出：data/annotations/manifest_split.csv

这是全项目最关键的一步。如果这里错了，后面所有指标都不可信。
"""

import csv
import random
from collections import defaultdict
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_SUBSET, ANNOTATIONS, SEED, VAL_RATIO, TEST_RATIO, SPLIT_FILE


def load_records():
    """读出所有图片，按商品 ID 分组。

    TODO 修改：group_id 怎么取取决于你的目录结构。
    这里假设 data/subset 下每个子文件夹名就是商品 ID。
    """
    groups = defaultdict(list)
    for image in sorted(DATA_SUBSET.rglob("*")):
        if image.suffix.lower() not in (".jpg", ".png"):
            continue
        # 父文件夹名作为商品 ID
        group_id = image.parent.name
        groups[group_id].append({
            "sample_id": image.stem,
            "path": str(image.relative_to(DATA_SUBSET.parent)),
            "group_id": group_id,
        })
    return groups


def assign_splits(groups):
    """把每个商品组分配到 train / val / test。"""
    rng = random.Random(SEED)
    all_groups = sorted(groups.keys())
    rng.shuffle(all_groups)

    n = len(all_groups)
    n_test = max(1, int(n * TEST_RATIO))
    n_val = max(1, int(n * VAL_RATIO))

    assignment = {}
    for i, gid in enumerate(all_groups):
        if i < n_test:
            assignment[gid] = "test"
        elif i < n_test + n_val:
            assignment[gid] = "val"
        else:
            assignment[gid] = "train"
    return assignment


def check_no_leak(records):
    """断言：同一个 group_id 只出现在一个集合里。"""
    seen = {}
    for row in records:
        gid, split = row["group_id"], row["split"]
        if gid in seen and seen[gid] != split:
            raise ValueError(f"数据泄漏：商品 {gid} 同时出现在 {seen[gid]} 和 {split}")
        seen[gid] = split
    print("分组互斥检查通过：没有商品跨集合。")


def main():
    groups = load_records()
    if not groups:
        print("没有找到图片，先运行 02_make_subset.py。")
        return

    assignment = assign_splits(groups)

    records = []
    for gid, items in groups.items():
        for item in items:
            item["split"] = assignment[gid]
            records.append(item)

    check_no_leak(records)

    out = ANNOTATIONS / SPLIT_FILE
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    for split in ("train", "val", "test"):
        count = sum(1 for r in records if r["split"] == split)
        gcount = sum(1 for g in assignment.values() if g == split)
        print(f"{split}: {count} 张图，{gcount} 个商品")

    print(f"划分清单已写入 {out}，进 Git，其他所有实验共用这一份。")
    print("注意：划分完成后冻结，不要反复调整测试集。")


if __name__ == "__main__":
    main()
