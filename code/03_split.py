"""待办第 7 步：按 item_ID 分组划分，确保组互斥。

做什么：LookBench 自带 query/gallery 划分。这里在 gallery 内部按 item_ID
分组，做训练/验证划分，并验证同一个 item_ID 不跨集合。

为什么关键：同一个商品的多张图如果分散到训练和验证集，指标会虚高。
这是课程 M4 数据泄漏那一节讲的核心问题。

产出：data/annotations/manifest_split.csv
"""

import csv
import random
from collections import defaultdict
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ANNOTATIONS, SEED, VAL_RATIO, SPLIT_FILE


def load_gallery():
    """读 02 脚本生成的 gallery 标注。"""
    path = ANNOTATIONS / "lookbench_gallery.csv"
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def group_by_item(records):
    """按 item_ID 分组。item_ID 为空的样本单独归到一组。"""
    groups = defaultdict(list)
    for r in records:
        key = r["item_ID"] or f"NO_ID_{r['sample_id']}"
        groups[key].append(r)
    return groups


def assign_splits(groups):
    """按组随机划分 train / val，冻结 test 由官方 query 承担。"""
    rng = random.Random(SEED)
    gids = sorted(groups.keys())
    rng.shuffle(gids)
    n = len(gids)
    n_val = max(1, int(n * VAL_RATIO))
    assignment = {}
    for i, gid in enumerate(gids):
        assignment[gid] = "val" if i < n_val else "train"
    return assignment


def check_no_leak(records):
    """断言：同一个 item_ID 只出现在一个集合。"""
    seen = {}
    for row in records:
        gid, split = row["item_ID"], row["split"]
        if gid in seen and seen[gid] != split:
            raise ValueError(f"数据泄漏：商品 {gid} 同时出现在 {seen[gid]} 和 {split}")
        seen[gid] = split
    print("组互斥检查通过：没有商品跨集合。")


def main():
    records = load_gallery()
    if not records:
        print("没有 gallery 标注，先运行 02_make_subset.py。")
        return

    groups = group_by_item(records)
    assignment = assign_splits(groups)

    out_records = []
    for r in records:
        key = r["item_ID"] or f"NO_ID_{r['sample_id']}"
        row = {
            "sample_id": r["sample_id"],
            "path": r["path"],
            "item_ID": r["item_ID"],
            "category": r["category"],
            "group_id": key,
            "split": assignment[key],
        }
        out_records.append(row)

    check_no_leak(out_records)

    out = ANNOTATIONS / SPLIT_FILE
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_records[0].keys()))
        writer.writeheader()
        writer.writerows(out_records)

    for split in ("train", "val"):
        count = sum(1 for r in out_records if r["split"] == split)
        gcount = sum(1 for v in assignment.values() if v == split)
        print(f"{split}: {count} 张图，{gcount} 个商品组")

    print(f"划分清单已写入 {out}，进 Git，所有实验共用这一份。")
    print("注意：测试用官方 query split，不参与训练，也不反复调参。")


if __name__ == "__main__":
    main()
