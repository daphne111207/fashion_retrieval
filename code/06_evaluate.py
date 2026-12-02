"""待办第 12 步：Recall@K 评价。

做什么：对每个查询，判断标注的正确商品有没有出现在前 K 位。
主指标是 Recall@1、Recall@5、Recall@10。
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import TOP_K
from retrieval import top_k


def recall_at_k(query_features, db_features, correct_indices, ks=(1, 5, 10)):
    """批量计算 Recall@K。

    query_features: 查询向量矩阵，形状 [查询数, 维度]
    db_features: 商品库向量矩阵，形状 [库大小, 维度]
    correct_indices: 每个查询对应的正确商品在库中的序号，长度等于查询数
    """
    hits = {k: 0 for k in ks}
    total = len(correct_indices)

    for qi, correct_idx in enumerate(correct_indices):
        order, _ = top_k(query_features[qi], db_features, None, k=max(ks))
        for k in ks:
            if correct_idx in order[:k]:
                hits[k] += 1

    return {k: hits[k] / total if total else 0.0 for k in ks}


def format_result(name, scores):
    """把结果格式化成一行，方便写进报告表格。"""
    parts = [f"{name}"]
    for k, v in sorted(scores.items()):
        parts.append(f"Recall@{k}={v:.4f}")
    return "  ".join(parts)


# TODO 待办第 15 步：失败案例分析
# 找出 correct_idx 不在前 10 位的查询，把这些查询存下来，做错误样本墙。
# 分类维度：背景干扰、姿态变化、光照遮挡、颜色相近但款式不同、标注问题。
def find_failures(query_features, db_features, correct_indices, query_paths, k=10):
    """返回检索失败的查询序号和原因待填列表。"""
    failures = []
    for qi, correct_idx in enumerate(correct_indices):
        order, _ = top_k(query_features[qi], db_features, None, k=k)
        if correct_idx not in order:
            failures.append({
                "query_index": qi,
                "query_path": query_paths[qi],
                "top_results": order.tolist(),
                "reason": "TODO_人工判断填背景/姿态/光照遮挡/款式相近/标注问题",
            })
    return failures
