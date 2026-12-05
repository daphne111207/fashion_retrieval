"""路线 A：按差异条件分层统计 Recall@1/5/10。

固定特征方法与预处理（与基线一致：color_hist 用 HSV，resnet50 用官方预处理），
只改变分组维度，看深度特征优势如何随条件变化。

三个分层维度：
  1) 按子集：real_studio_flat / aigen_studio / real_streetlook（难度递增）
  2) 按 category：逐类统计，并客观划分"颜色主导型 / 款式主导型"
     —— 划分依据是该类别商品图的 HSV 饱和度+明度离散度（离散度低=颜色相近=款式主导型），
        不凭感觉；阈值取全部类别离散度的中位数。
  3) 按 main_attribute：对高频属性分组统计。

输出：results/stratified_by_subset.csv, stratified_by_category.csv,
      stratified_by_attribute.csv

运行方式与 08 相同（code/ 目录撞名，用 runpy 从父目录启动）。
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ANNOTATIONS, RESULTS, SEED, TOP_K
from features import color_histogram, ResNet50Extractor

np.random.seed(SEED)

SUBSETS = ["real_studio_flat", "aigen_studio", "real_streetlook"]
KS = (1, 5, 10)


def load_annotations(subset, split):
    if subset == "real_studio_flat":
        path = ANNOTATIONS / f"lookbench_{split}.csv"
    else:
        path = ANNOTATIONS / f"{subset}_{split}.csv"
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_item_index(gallery_rows):
    index = {}
    for i, row in enumerate(gallery_rows):
        if row.get("item_ID"):
            index.setdefault(row["item_ID"], []).append(i)
    return index


def extract(q_paths, g_paths, method, extractor=None):
    def one(paths):
        vecs = []
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                img = np.zeros((224, 224, 3), dtype=np.uint8)
            if method == "color_hist":
                vecs.append(color_histogram(img, color_space="HSV"))
            else:
                vecs.append(extractor(img))
        return np.stack(vecs)
    return one(q_paths), one(g_paths)


def cosine_topk(query, database, k=TOP_K):
    q = np.asarray(query, dtype=np.float32)
    db = np.asarray(database, dtype=np.float32)
    scores = (db @ q) / (np.linalg.norm(db, axis=1) * np.linalg.norm(q) + 1e-12)
    return np.argsort(-scores, kind="stable")[:k]


def per_query_hits(q_vec, g_vec, query_rows, item_index):
    """返回每个 query 的命中向量 {k: 0/1}，供任意分组聚合。"""
    hits = []
    for qi, row in enumerate(query_rows):
        target = item_index.get(row["item_ID"], [])
        h = {k: 0 for k in KS}
        if target:
            order = cosine_topk(q_vec[qi], g_vec, k=max(KS))
            for k in KS:
                h[k] = int(any(t in order[:k] for t in target))
        hits.append(h)
    return hits


def agg(hits, indices):
    if not indices:
        return None
    n = len(indices)
    return {k: sum(hits[i][k] for i in indices) / n for k in KS} | {"n": n}


def write_csv(path, rows):
    if not rows:
        print(f"  无数据，跳过 {path.name}", flush=True)
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  已写 {path.name} ({len(rows)} 行)", flush=True)


def category_color_spread(gallery_rows):
    """客观计算每类商品图的颜色离散度：取 HSV 的 S/V 通道标准差均值。"""
    cat_vals = defaultdict(list)
    for row in gallery_rows:
        img = cv2.imread(str(row["path"]))
        if img is None:
            continue
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        spread = float((hsv[:, :, 1].std() + hsv[:, :, 2].std()) / 2)
        cat_vals[row["category"]].append(spread)
    return {c: float(np.mean(v)) for c, v in cat_vals.items() if v}


def main():
    # 只为 resnet50 加载一次模型
    print("加载 ResNet-50 ...", flush=True)
    extractor = ResNet50Extractor()

    subset_rows = []
    cat_rows = []
    attr_rows = []
    all_cat_spreads = {}

    for subset in SUBSETS:
        q = load_annotations(subset, "query")
        g = load_annotations(subset, "gallery")
        if q is None or g is None:
            print(f"[{subset}] 标注缺失，跳过（先跑 08b 抽图）", flush=True)
            continue
        print(f"\n=== [{subset}] 查询 {len(q)} / 商品 {len(g)} ===", flush=True)
        item_index = build_item_index(g)
        q_paths = [r["path"] for r in q]
        g_paths = [r["path"] for r in g]

        for method, ext in [("color_hist", None), ("resnet50", extractor)]:
            print(f"  抽取 {method} 特征 ...", flush=True)
            qv, gv = extract(q_paths, g_paths, method, ext)
            hits = per_query_hits(qv, gv, q, item_index)

            all_idx = list(range(len(q)))
            s = agg(hits, all_idx)
            if s:
                subset_rows.append({"subset": subset, "method": method, **s})

            # 按 main_attribute 分层（至少 8 个样本才统计）
            attr_idx = defaultdict(list)
            for i, row in enumerate(q):
                if row.get("main_attribute"):
                    attr_idx[row["main_attribute"]].append(i)
            for attr, idx in attr_idx.items():
                if len(idx) >= 8:
                    s = agg(hits, idx)
                    attr_rows.append({"subset": subset, "method": method,
                                      "main_attribute": attr, **s})

            # 按 category 分层（至少 8 个样本才统计）
            cat_idx = defaultdict(list)
            for i, row in enumerate(q):
                if row.get("category"):
                    cat_idx[row["category"]].append(i)
            for cat, idx in cat_idx.items():
                if len(idx) >= 8:
                    s = agg(hits, idx)
                    cat_rows.append({"subset": subset, "method": method,
                                     "category": cat, **s})
            # 颜色离散度只在 resnet50 那一轮算一次即可（与特征无关）
            if ext is None:
                all_cat_spreads[subset] = category_color_spread(g)

    write_csv(RESULTS / "stratified_by_subset.csv", subset_rows)
    write_csv(RESULTS / "stratified_by_attribute.csv", attr_rows)
    write_csv(RESULTS / "stratified_by_category.csv", cat_rows)

    # 颜色主导 / 款式主导归类：离散度低 = 颜色相近 = 款式主导型
    if all_cat_spreads:
        merged = []
        global_vals = [v for d in all_cat_spreads.values() for v in d.values()]
        if global_vals:
            threshold = float(np.median(global_vals))
            print(f"\n颜色离散度中位数阈值: {threshold:.2f}", flush=True)
            cat_type = {}
            for cat, spread in sorted(sum([list(d.items()) for d in all_cat_spreads.values()], [])):
                t = "款式主导型" if spread < threshold else "颜色主导型"
                cat_type[cat] = t
            for row in cat_rows:
                merged.append({**row, "cat_type": cat_type.get(row["category"], "未知"),
                               "color_spread": round(all_cat_spreads.get(row.get("subset", ""), {}).get(row["category"], 0), 2)})
            write_csv(RESULTS / "stratified_by_cat_type.csv", merged)
            print("  类别归类（离散度低=款式主导型）:", flush=True)
            for c, t in sorted(cat_type.items(), key=lambda x: x[0]):
                print(f"    {c}: {t}", flush=True)

    print("\n路线 A 分层统计完成", flush=True)


if __name__ == "__main__":
    main()
