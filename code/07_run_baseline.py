"""待办第 13 步：串起整条流程，跑第一次基线对比。

做什么：用同一份测试集，分别跑传统特征和深度特征，出一张对比表。
产出：results/baseline.csv

这个文件是总入口。前面 01 到 06 的产物都在这里被用上。
"""

import csv
import sys
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR.parent))
sys.path.insert(0, str(CODE_DIR))
from config import ANNOTATIONS, RESULTS, SPLIT_FILE
from features import extract_for_manifest
from evaluate import recall_at_k, format_result


def build_retrieval_db(manifest_path, method):
    """从清单的 train 部分建商品库，test 部分作为查询。

    TODO 第 11 步：这里要和你的标注结构对齐。
    DeepFashion 的标注里会有"查询图→正确商品图"的对应关系，
    你需要把它解析成 correct_indices，也就是每个查询在库里的正确序号。
    """
    rows = list(csv.DictReader(open(manifest_path, encoding="utf-8")))
    db_rows = [r for r in rows if r["split"] == "train"]
    query_rows = [r for r in rows if r["split"] == "test"]

    print(f"商品库 {len(db_rows)} 张，查询 {len(query_rows)} 张")

    # TODO 填写：把查询和正确商品对应起来
    # correct_indices = 解析标注得到
    correct_indices = None
    if correct_indices is None:
        print("请先解析标注，填出 correct_indices 再运行。")
        return None, None, None

    return db_rows, query_rows, correct_indices


def main():
    manifest = ANNOTATIONS / SPLIT_FILE
    if not manifest.exists():
        print(f"找不到划分清单 {manifest}，先运行 03_split.py。")
        return

    results = []
    # TODO 第 13 步：先跑通一种方法，再加另一种。
    # 建议顺序：color_hist → resnet50，不要两个一起上。
    for method in ("color_hist", "resnet50"):
        feat_path = RESULTS / f"features_{method}.npy"
        if not feat_path.exists():
            print(f"缺少 {feat_path}，先运行 extract_for_manifest 生成特征。")
            continue
        matrix = np.load(feat_path)
        print(f"{method}: 载入特征矩阵 {matrix.shape}")

        # TODO 用 build_retrieval_db 的结果切分 query 和 db，算 Recall
        # score = recall_at_k(query_feats, db_feats, correct_indices)
        # print(format_result(method, score))
        # results.append({"method": method, **score})

    if results:
        out = RESULTS / "baseline.csv"
        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"对比表已写入 {out}")
    else:
        print("还没有可对比的结果。按 TODO 逐个填完再跑。")


if __name__ == "__main__":
    main()
