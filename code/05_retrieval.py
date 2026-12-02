"""待办第 11 步：余弦相似度 Top-K 检索。

做什么：给一张查询图，算它和商品库所有图的余弦相似度，排序返回前 K 个。
注意方向：余弦分数越大越相似，欧氏距离才是越小越近，别写反。
"""

import numpy as np
from config import TOP_K


def cosine_scores(query, database):
    """算一个查询向量对数据库所有向量的余弦相似度。"""
    q = np.asarray(query, dtype=np.float32)
    db = np.asarray(database, dtype=np.float32)
    q_norm = np.linalg.norm(q)
    db_norms = np.linalg.norm(db, axis=1)
    if q_norm == 0 or np.any(db_norms == 0):
        raise ValueError("存在零向量，余弦相似度无定义，请先检查特征提取")
    return (db @ q) / (db_norms * q_norm)


def top_k(query, database, paths, k=TOP_K):
    """返回前 K 个结果的序号和分数。"""
    scores = cosine_scores(query, database)
    order = np.argsort(-scores, kind="stable")[:k]
    return order, scores[order]


def show_results(query_path, result_paths, scores, true_path=None):
    """可视化查询、检索结果和正确匹配。用于失败案例分析。"""
    import matplotlib.pyplot as plt
    import cv2

    n = len(result_paths)
    fig, axes = plt.subplots(1, n + 2, figsize=(3 * (n + 2), 3))

    axes[0].imshow(cv2.cvtColor(cv2.imread(str(query_path)), cv2.COLOR_BGR2RGB))
    axes[0].set_title("query")
    axes[0].axis("off")

    for i, (p, s) in enumerate(zip(result_paths, scores)):
        axes[i + 1].imshow(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))
        axes[i + 1].set_title(f"top{i+1} {s:.3f}")
        axes[i + 1].axis("off")

    if true_path is not None:
        axes[-1].imshow(cv2.cvtColor(cv2.imread(str(true_path)), cv2.COLOR_BGR2RGB))
        axes[-1].set_title("true match")
    else:
        axes[-1].set_title("no label")
    axes[-1].axis("off")

    plt.tight_layout()
    return fig
