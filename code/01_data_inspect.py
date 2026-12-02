"""待办第 6 步：数据质量检查。

做什么：扫描图片，记录损坏、重复、尺寸异常，只记录不删除。
产出：results/quality_report.csv

这份脚本故意写得直接：每一行图片路径都检查一遍，结果写表。
"""

import csv
import hashlib
from pathlib import Path

import cv2

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_SUBSET, RESULTS


def file_sha256(path):
    """算文件哈希，用于发现完全相同的重复文件。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_one(path):
    """检查单张图片，返回一条记录。"""
    record = {
        "path": str(path),
        "file_sha256": file_sha256(path),
        "status": "ok",
        "height": "",
        "width": "",
        "channels": "",
    }
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        record["status"] = "decode_failed"
        return record
    record["height"] = image.shape[0]
    record["width"] = image.shape[1]
    record["channels"] = image.shape[2] if len(image.shape) == 3 else 1
    return record


def main():
    # TODO 修改：确认要检查哪一层的图片。默认检查工作子集。
    image_dir = DATA_SUBSET
    paths = sorted(list(image_dir.rglob("*.jpg")) + list(image_dir.rglob("*.png")))
    if not paths:
        print(f"没有找到图片，请检查目录：{image_dir}")
        return

    records = [inspect_one(p) for p in paths]

    # 统计完全重复文件
    seen = {}
    for r in records:
        seen.setdefault(r["file_sha256"], []).append(r["path"])
    duplicate_groups = [v for v in seen.values() if len(v) > 1]

    out = RESULTS / "quality_report.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    failed = sum(1 for r in records if r["status"] != "ok")
    print(f"检查图片 {len(records)} 张")
    print(f"解码失败 {failed} 张")
    print(f"完全重复组 {len(duplicate_groups)} 组")
    print(f"报告已写入 {out}")
    print("注意：这一步只记录不删除。删哪些要在报告里说明理由。")


if __name__ == "__main__":
    main()
