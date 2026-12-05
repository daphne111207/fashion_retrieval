"""为多个 LookBench 子集各抽取一份工作子集（路径 A 按子集分层用）。

与 02_make_subset.py 的区别：每个子集用独立的图片目录和标注文件名，互不覆盖：
  图片:   data/subset/<subset>/query/*.jpg , data/subset/<subset>/gallery/*.jpg
  标注:   data/annotations/<subset>_query.csv , <subset>_gallery.csv

用法：
  python code/08b_make_subset_multi.py aigen_studio real_streetlook
（不传参数则处理 config 中除 real_studio_flat 外的全部子集）
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ANNOTATIONS, DATA_SUBSET, LOOKBENCH_FILES

LIMIT_QUERY = 300
LIMIT_GALLERY = 3000


def process_split(subset, split, limit):
    parquet = DATA_SUBSET / LOOKBENCH_FILES[subset][split].replace("/", "_")
    if not parquet.exists():
        # 兼容 setup 脚本下载的无前缀命名
        parquet = DATA_SUBSET / f"{split}.parquet"
    df = pd.read_parquet(parquet)
    rows = df.to_dict("records")[:limit]

    out_dir = DATA_SUBSET / subset / split
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for i, row in enumerate(rows):
        filename = f"{split}_{i:06d}.jpg"
        out_path = out_dir / filename
        if not out_path.exists():
            img = row.get("image")
            try:
                if hasattr(img, "save"):
                    img.convert("RGB").save(out_path, format="JPEG", quality=95)
                elif isinstance(img, dict):
                    data = img.get("bytes")
                    if data:
                        out_path.write_bytes(data)
                elif img is not None:
                    out_path.write_bytes(img)
            except Exception:
                pass
        records.append({
            "sample_id": f"{split}_{i:06d}",
            "path": str(out_path),
            "item_ID": row.get("item_ID", ""),
            "category": row.get("category", ""),
            "main_attribute": row.get("main_attribute", ""),
            "other_attributes": row.get("other_attributes", ""),
            "bbox": row.get("bbox", ""),
            "difficulty": row.get("difficulty", ""),
        })
        if (i + 1) % 200 == 0:
            print(f"    {subset}/{split} 已处理 {i+1}/{len(rows)}", flush=True)

    csv_path = ANNOTATIONS / f"{subset}_{split}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"    {split}: {len(records)} 张, 标注 {csv_path.name}", flush=True)
    return records


def main():
    subsets = sys.argv[1:] or [s for s in LOOKBENCH_FILES if s != "real_studio_flat"]
    for subset in subsets:
        print(f"=== 子集 {subset} ===", flush=True)
        q = process_split(subset, "query", LIMIT_QUERY)
        g = process_split(subset, "gallery", LIMIT_GALLERY)
        gids = {r["item_ID"] for r in g}
        matched = sum(1 for r in q if r["item_ID"] in gids)
        print(f"  匹配 {matched}/{len(q)}", flush=True)
    print("全部子集抽图完成", flush=True)


if __name__ == "__main__":
    main()
