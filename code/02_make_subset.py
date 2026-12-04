"""待办第 3 步：下载 LookBench 并抽工作子集。

做什么：从 Hugging Face 国内镜像下载 query.parquet 和 gallery.parquet，
提取图片到 data/subset，并写出标注清单。

为什么换数据集：DeepFashion Consumer-to-shop 需要签协议、用机构邮箱申请
解压密码，图片加密，无法立即拿到。LookBench 是 Apache-2.0 公开数据集，
自带 query/gallery 划分和 item_ID 匹配标注，可直接下载，且更贴合本项目
"按差异条件分层"的精细化实验设计。

产出：
1. data/subset/query/ 下的查询图
2. data/subset/gallery/ 下的商品图
3. data/annotations/lookbench_query.csv 和 lookbench_gallery.csv

依赖：pyarrow 或 datasets（Colab 自带）。本地 Python 3.13 装不上 pyarrow，
所以本脚本建议在 Colab 运行。
"""

import csv
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    DATA_SUBSET, ANNOTATIONS, LOOKBENCH_BASE_URL, LOOKBENCH_FILES,
    LOOKBENCH_CONFIG, DATASET_VERSION,
)


def download_parquet(filename):
    """下载一个 parquet 文件，返回本地路径。已存在则跳过。"""
    dest = DATA_SUBSET / filename
    if dest.exists():
        print(f"已存在，跳过下载：{dest}")
        return dest
    url = f"{LOOKBENCH_BASE_URL}/{filename}"
    print(f"下载 {filename} ...")
    urllib.request.urlretrieve(url, dest)
    print(f"完成，大小 {dest.stat().st_size / 1024 / 1024:.1f} MB")
    return dest


def read_parquet_rows(path):
    """读 parquet，返回字典列表。优先 pandas+pyarrow，避免 datasets 缓存误读旧文件。"""
    try:
        import pandas as pd
        return pd.read_parquet(path).to_dict("records")
    except ImportError:
        pass
    try:
        from datasets import load_dataset
        table = load_dataset("parquet", data_files=str(path), split="train")
        return list(table)
    except ImportError as e:
        raise RuntimeError(
            "需要 pyarrow 或 datasets 才能读 parquet。请在 Colab 运行本脚本。"
        ) from e


def save_image(image_value, out_path):
    """把 parquet 里的 image 字段写成图片文件。

    兼容三种情况：datasets 解码后的 PIL Image（最常见）、
    原始 bytes、以及 {"bytes": ...} 字典。
    """
    if out_path.exists():
        return
    if image_value is None:
        return
    if hasattr(image_value, "save"):
        image_value.convert("RGB").save(out_path, format="JPEG", quality=95)
        return
    if isinstance(image_value, dict):
        data = image_value.get("bytes")
    else:
        data = image_value
    if data is None:
        return
    with open(out_path, "wb") as f:
        f.write(data)


def process_split(split_name, relative_path, limit=None):
    """处理一个 split（query 或 gallery），返回标注行列表。"""
    parquet_path = download_parquet(relative_path.replace("/", "_"))
    rows = read_parquet_rows(parquet_path)
    if limit:
        rows = rows[:limit]

    out_dir = DATA_SUBSET / split_name
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for i, row in enumerate(rows):
        filename = f"{split_name}_{i:06d}.jpg"
        save_image(row.get("image"), out_dir / filename)
        records.append({
            "sample_id": f"{split_name}_{i:06d}",
            "path": str(out_dir / filename),
            "item_ID": row.get("item_ID", ""),
            "category": row.get("category", ""),
            "main_attribute": row.get("main_attribute", ""),
            "other_attributes": row.get("other_attributes", ""),
            "bbox": row.get("bbox", ""),
            "difficulty": row.get("difficulty", ""),
        })
        if (i + 1) % 200 == 0:
            print(f"  {split_name} 已处理 {i + 1}/{len(rows)}")

    csv_path = ANNOTATIONS / f"lookbench_{split_name}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print(f"{split_name}: {len(records)} 张图，标注写入 {csv_path}")
    return records


def main():
    files = LOOKBENCH_FILES[LOOKBENCH_CONFIG]
    print(f"数据集：LookBench {DATASET_VERSION}，子集：{LOOKBENCH_CONFIG}")

    # TODO 实验规模：先用 limit=300 跑通流程，跑通后改为 None 用全量。
    # real_studio_flat 全量是 query 1011 / gallery 62226。
    limit = 300

    query = process_split("query", files["query"], limit=limit)
    gallery = process_split("gallery", files["gallery"], limit=limit * 10)

    # 统计匹配情况：有多少 query 的 item_ID 在 gallery 里能找到
    gallery_ids = {r["item_ID"] for r in gallery}
    matched = sum(1 for r in query if r["item_ID"] in gallery_ids)
    print(f"查询中能在商品库找到匹配的：{matched}/{len(query)}")
    print("下一步：运行 03_split.py 做组互斥检查。")


if __name__ == "__main__":
    main()
