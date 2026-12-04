"""待办第 13 步：跑第一次基线对比。

做什么：用 LookBench 官方 query 作查询、gallery 作商品库，
分别跑传统特征和深度特征，算 Recall@1/5/10，出一张对比表。

产出：results/baseline.csv

设计说明：
1. 测试集用官方 query，冻结不调参。
2. gallery 内部按 item_ID 建索引，同款多图算作同一个商品。
3. 每次只改一个变量（特征方法或预处理），保证对照公平。
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR.parent))
sys.path.insert(0, str(CODE_DIR))
from config import ANNOTATIONS, RESULTS
from features import color_histogram, hog_feature, ResNet50Extractor
from retrieval import top_k
from evaluate import format_result


def load_annotations(name):
    path = ANNOTATIONS / f"lookbench_{name}.csv"
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_item_index(gallery):
    """item_ID -> 该商品在 gallery 中的所有行号。"""
    index = defaultdict(list)
    for i, row in enumerate(gallery):
        if row["item_ID"]:
            index[row["item_ID"]].append(i)
    return index


def compute_recall(query_vectors, gallery_vectors, query_rows, item_index, ks=(1, 5, 10)):
    """对每个 query，判断同款商品的任一图是否出现在前 K 位。"""
    hits = {k: 0 for k in ks}
    valid = 0
    for qi, row in enumerate(query_rows):
        target = item_index.get(row["item_ID"], [])
        if not target:
            continue
        valid += 1
        order, _ = top_k(query_vectors[qi], gallery_vectors, None, k=max(ks))
        for k in ks:
            if any(t in order[:k] for t in target):
                hits[k] += 1
    return {k: hits[k] / valid if valid else 0.0 for k in ks}, valid


def extract(method, paths):
    """按方法抽取一批图的特征向量。"""
    import cv2
    vectors = []
    if method == "resnet50":
        extractor = ResNet50Extractor()
        for p in paths:
            img = cv2.imread(str(p))
            vectors.append(extractor(img))
    elif method == "color_hist":
        for p in paths:
            img = cv2.imread(str(p))
            vectors.append(color_histogram(img, color_space="HSV"))
    elif method == "hog":
        for p in paths:
            img = cv2.imread(str(p))
            vectors.append(hog_feature(img))
    else:
        raise ValueError(f"未知方法：{method}")
    return np.stack(vectors)


def main():
    import cv2

    def readable(row):
        """过滤掉不存在或 OpenCV 读不出来的图片，避免 cvtColor 空图报错。"""
        p = Path(row["path"])
        return p.exists() and cv2.imread(str(p)) is not None

    query_all = load_annotations("query")
    gallery_all = load_annotations("gallery")
    query = [r for r in query_all if readable(r)]
    gallery = [r for r in gallery_all if readable(r)]
    print(f"过滤不可读图片：query {len(query_all) - len(query)} 张，gallery {len(gallery_all) - len(gallery)} 张")
    if not query or not gallery:
        print("没有可用标注，先运行 02_make_subset.py。")
        return

    item_index = build_item_index(gallery)
    print(f"查询 {len(query)} 张，商品库 {len(gallery)} 张，商品 {len(item_index)} 个")

    # TODO 第 13 步：先跑 color_hist，跑通后再加 resnet50。
    # 两个一起跑会比较慢，零基础建议逐个来。
    methods = ["color_hist", "resnet50"]

    results = []
    for method in methods:
        print(f"\n正在抽取 {method} 特征 ...")
        q_vec = extract(method, [r["path"] for r in query])
        g_vec = extract(method, [r["path"] for r in gallery])
        score, valid = compute_recall(q_vec, g_vec, query, item_index)
        line = format_result(method, score)
        print(f"{line}  (有效查询 {valid})")
        results.append({"method": method, **score, "valid_queries": valid})

    out = RESULTS / "baseline.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\n对比表已写入 {out}")


if __name__ == "__main__":
    main()
