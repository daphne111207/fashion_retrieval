"""路线 B：预处理敏感度对照（E1-E5）。

一次只改一个变量，其余全部固定：
  变量一 颜色空间：RGB / HSV（只对颜色直方图有意义；ResNet 走官方规范）
  变量二 几何处理：stretch 直接拉伸 / crop 保比例中心裁剪

固定项：数据划分、查询集(300)、商品库(3000)、随机种子、特征方法本身。
指标：Recall@1/5/10，判断同款 item_ID 的任一图进入 Top-K 即命中。

运行（注意 code/ 目录与标准库 code 模块撞名，需用 runpy 方式从父目录启动）：
  cd D:/cv_project
  python -u -c 'import os,sys,runpy,code,pdb; os.chdir("D:/cv_project/fashion_retrieval"); \
    sys.path.insert(0,"D:/cv_project/fashion_retrieval/code"); \
    runpy.run_path("D:/cv_project/fashion_retrieval/code/08_preprocess_ablation.py",run_name="__main__")'
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ANNOTATIONS, RESULTS, SEED, TOP_K
from features import color_histogram, ResNet50Extractor

np.random.seed(SEED)

IMAGE_SIZE = 224


def load_annotations(split):
    path = ANNOTATIONS / f"lookbench_{split}.csv"
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_item_index(gallery_rows):
    index = {}
    for i, row in enumerate(gallery_rows):
        if row.get("item_ID"):
            index.setdefault(row["item_ID"], []).append(i)
    return index


def geom_transform(image_bgr, mode):
    """几何处理。mode: stretch 直接拉伸到 224x224；crop 保比例短边缩放后中心裁剪。"""
    h, w = image_bgr.shape[:2]
    if mode == "stretch":
        return cv2.resize(image_bgr, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    if mode == "crop":
        scale = IMAGE_SIZE / min(h, w)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        y0 = (new_h - IMAGE_SIZE) // 2
        x0 = (new_w - IMAGE_SIZE) // 2
        return resized[y0:y0 + IMAGE_SIZE, x0:x0 + IMAGE_SIZE]
    raise ValueError(f"未知几何处理：{mode}")


def read_image(path):
    img = cv2.imread(str(path))
    if img is None:
        return None
    return img


def extract_hist(paths, color_space, geom):
    vectors = []
    for p in paths:
        img = read_image(p)
        if img is None:
            img = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        img = geom_transform(img, geom)
        # RGB 分支需用 3 维 bins 匹配 3 通道；HSV 分支函数内固定 2 维
        if color_space == "RGB":
            vectors.append(color_histogram(img, color_space="RGB", bins=(8, 8, 8)))
        else:
            vectors.append(color_histogram(img, color_space=color_space))
    return np.stack(vectors)


def extract_resnet(paths, extractor):
    vectors = []
    for p in paths:
        img = read_image(p)
        if img is None:
            img = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        vectors.append(extractor(img))
    return np.stack(vectors)


def cosine_topk(query, database, k=TOP_K):
    q = np.asarray(query, dtype=np.float32)
    db = np.asarray(database, dtype=np.float32)
    qn = np.linalg.norm(q)
    dn = np.linalg.norm(db, axis=1)
    scores = (db @ q) / (dn * qn + 1e-12)
    return np.argsort(-scores, kind="stable")[:k]


def compute_recall(q_vec, g_vec, query_rows, item_index, ks=(1, 5, 10)):
    hits = {k: 0 for k in ks}
    valid = 0
    for qi, row in enumerate(query_rows):
        target = item_index.get(row["item_ID"], [])
        if not target:
            continue
        valid += 1
        order = cosine_topk(q_vec[qi], g_vec, k=max(ks))
        for k in ks:
            if any(t in order[:k] for t in target):
                hits[k] += 1
    return {k: hits[k] / valid if valid else 0.0 for k in ks}, valid


def main():
    query = load_annotations("query")
    gallery = load_annotations("gallery")
    item_index = build_item_index(gallery)
    q_paths = [r["path"] for r in query]
    g_paths = [r["path"] for r in gallery]
    print(f"固定数据: 查询 {len(query)} 张, 商品库 {len(gallery)} 张, 商品 {len(item_index)} 个", flush=True)

    results = []

    # E1: 颜色直方图 RGB + 拉伸
    print("E1 颜色直方图 RGB + 拉伸 ...", flush=True)
    qv = extract_hist(q_paths, "RGB", "stretch")
    gv = extract_hist(g_paths, "RGB", "stretch")
    score, valid = compute_recall(qv, gv, query, item_index)
    results.append({"exp": "E1", "method": "color_hist", "color": "RGB", "geom": "stretch", **score, "valid_queries": valid})
    print(f"  R@1={score[1]:.4f} R@5={score[5]:.4f} R@10={score[10]:.4f}", flush=True)

    # E2: 颜色直方图 HSV + 拉伸
    print("E2 颜色直方图 HSV + 拉伸 ...", flush=True)
    qv = extract_hist(q_paths, "HSV", "stretch")
    gv = extract_hist(g_paths, "HSV", "stretch")
    score, valid = compute_recall(qv, gv, query, item_index)
    results.append({"exp": "E2", "method": "color_hist", "color": "HSV", "geom": "stretch", **score, "valid_queries": valid})
    print(f"  R@1={score[1]:.4f} R@5={score[5]:.4f} R@10={score[10]:.4f}", flush=True)

    # E3: 颜色直方图 HSV + 保比例裁剪
    print("E3 颜色直方图 HSV + 保比例裁剪 ...", flush=True)
    qv = extract_hist(q_paths, "HSV", "crop")
    gv = extract_hist(g_paths, "HSV", "crop")
    score, valid = compute_recall(qv, gv, query, item_index)
    results.append({"exp": "E3", "method": "color_hist", "color": "HSV", "geom": "crop", **score, "valid_queries": valid})
    print(f"  R@1={score[1]:.4f} R@5={score[5]:.4f} R@10={score[10]:.4f}", flush=True)

    # E4/E5: ResNet-50 官方预处理，几何用拉伸/裁剪替换其默认(Resize232+CenterCrop224)
    print("加载 ResNet-50 ...", flush=True)
    extractor = ResNet50Extractor()

    # 官方预处理本身就是保比例中心裁剪(Resize 232 -> CenterCrop 224)，对应 E5
    print("E5 ResNet-50 官方(保比例中心裁剪) ...", flush=True)
    qv = extract_resnet(q_paths, extractor)
    gv = extract_resnet(g_paths, extractor)
    score, valid = compute_recall(qv, gv, query, item_index)
    results.append({"exp": "E5", "method": "resnet50", "color": "official", "geom": "crop", **score, "valid_queries": valid})
    print(f"  R@1={score[1]:.4f} R@5={score[5]:.4f} R@10={score[10]:.4f}", flush=True)

    # E4: 把 ResNet 预处理改成直接拉伸到 224（覆盖 extractor 的 preprocess）
    print("E4 ResNet-50 拉伸 ...", flush=True)
    from paddle.vision import transforms as T
    import paddle
    extractor.preprocess = T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                    data_format="CHW"),
    ])
    qv = extract_resnet(q_paths, extractor)
    gv = extract_resnet(g_paths, extractor)
    score, valid = compute_recall(qv, gv, query, item_index)
    results.append({"exp": "E4", "method": "resnet50", "color": "official", "geom": "stretch", **score, "valid_queries": valid})
    print(f"  R@1={score[1]:.4f} R@5={score[5]:.4f} R@10={score[10]:.4f}", flush=True)

    out = RESULTS / "preprocess_ablation.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        fields = ["exp", "method", "color", "geom", 1, 5, 10, "valid_queries"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    print(f"\n预处理对照表已写入 {out}", flush=True)

    print("\n=== 差分解读 ===", flush=True)
    by = {r["exp"]: r for r in results}
    for a, b, label in [("E1", "E2", "颜色空间 RGB->HSV (直方图)"),
                        ("E2", "E3", "几何处理 拉伸->裁剪 (直方图)"),
                        ("E4", "E5", "几何处理 拉伸->裁剪 (ResNet)")]:
        if a in by and b in by:
            print(f"{label}: R@5 {by[a][5]:.4f} -> {by[b][5]:.4f} (Δ={by[b][5]-by[a][5]:+.4f})", flush=True)


if __name__ == "__main__":
    main()
