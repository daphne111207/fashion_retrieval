"""待办第 9、10 步：两类特征提取。

传统特征：颜色直方图或 HOG，二选一先跑通。
深度特征：预训练 ResNet-50，去掉分类头，取特征向量。

每个函数都做成"输入一张图，输出一个向量"，后面检索只认这个接口。
"""

import cv2
import numpy as np
from pathlib import Path

try:
    import torch
    import torchvision.models as models
    import torchvision.transforms as T
except ImportError:
    torch = None


def color_histogram(image_bgr, color_space="HSV", bins=(16, 8)):
    """颜色直方图特征。

    TODO 第 9 步：先决定用 RGB 还是 HSV。
    HSV 的 H 对光照变化更稳，适合服装检索；这是预处理对照实验的变量 A。
    """
    if color_space == "HSV":
        converted = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        channels = [0, 1]
        ranges = [0, 180, 0, 256]
    else:
        channels = [0, 1, 2]
        ranges = [0, 256, 0, 256, 0, 256]

    hist = cv2.calcHist([converted], channels, None, list(bins), ranges)
    vector = hist.reshape(-1).astype(np.float32)
    # L1 归一化，让不同大小的图可比
    return vector / max(float(vector.sum()), 1e-12)


def hog_feature(image_bgr):
    """HOG 特征。需要安装 scikit-image。

    TODO 第 9 步：颜色直方图和 HOG 二选一作为传统基线。
    两个都做也可以，但先把一个跑通。
    """
    from skimage.feature import hog

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    value = gray.astype(np.float32) / 255.0
    feature = hog(
        value,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return feature.astype(np.float32)


class ResNet50Extractor:
    """预训练 ResNet-50 特征提取器，冻结骨干。

    TODO 第 10 步：确认权重能下载。第一次运行会联网下载权重。
    权重版本要记录下来，保证可复现。
    """

    def __init__(self, device=None):
        if torch is None:
            raise RuntimeError("需要安装 torch 和 torchvision")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        weights = models.ResNet50_Weights.IMAGENET1K_V1
        self.preprocess = weights.transforms()
        model = models.resnet50(weights=weights)
        # 去掉最后的分类层，取 2048 维特征
        model.fc = torch.nn.Identity()
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        self.model = model.to(self.device)
        self.weight_name = "ResNet50_Weights.IMAGENET1K_V1"

    def __call__(self, image_bgr):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        # OpenCV 图是 numpy HWC，转成 PIL 再交给官方预处理
        from PIL import Image
        pil = Image.fromarray(rgb)
        tensor = self.preprocess(pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feature = self.model(tensor)
        return feature.cpu().numpy().reshape(-1).astype(np.float32)


def extract_for_manifest(manifest_path, method="resnet50", out_path=None):
    """按划分清单批量抽特征，保存成 npy 文件。

    TODO 第 10 步之后调用：把 train/val/test 三套特征都存下来。
    """
    import csv
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from config import DATA_SUBSET, RESULTS

    rows = list(csv.DictReader(open(manifest_path, encoding="utf-8")))
    extractor = ResNet50Extractor() if method == "resnet50" else None

    features, paths = [], []
    for row in rows:
        rel = Path(row["path"])
        full = DATA_SUBSET.parent / rel if not rel.is_absolute() else rel
        image = cv2.imread(str(full))
        if image is None:
            continue
        if method == "resnet50":
            feat = extractor(image)
        elif method == "color_hist":
            feat = color_histogram(image)
        elif method == "hog":
            feat = hog_feature(image)
        else:
            raise ValueError(f"未知方法：{method}")
        features.append(feat)
        paths.append(str(full))

    matrix = np.stack(features)
    if out_path is None:
        out_path = RESULTS / f"features_{method}.npy"
    np.save(out_path, matrix)
    print(f"{method}: {matrix.shape[0]} 个向量，每维 {matrix.shape[1]}，已存 {out_path}")
    return matrix
