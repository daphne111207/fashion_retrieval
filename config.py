"""全局配置。所有路径和参数集中在这里，其他脚本从此处读取。

本地运行和 Colab 运行用自动探测区分，不需要手动改路径。
"""

from pathlib import Path

try:
    from google.colab import drive
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    # Colab 中把仓库挂载到 /content/drive/MyDrive/fashion_retrieval
    ROOT = Path("/content/drive/MyDrive/fashion_retrieval")
else:
    # 本地运行时，以本文件所在目录为根
    ROOT = Path(__file__).resolve().parent

DATA_RAW = ROOT / "data" / "raw"
DATA_SUBSET = ROOT / "data" / "subset"
ANNOTATIONS = ROOT / "data" / "annotations"
RESULTS = ROOT / "results"
REPORT = ROOT / "report"

for _p in (DATA_RAW, DATA_SUBSET, ANNOTATIONS, RESULTS, REPORT):
    _p.mkdir(parents=True, exist_ok=True)

# 实验参数。第一次跑基线时保持默认值，不要急着调。
IMAGE_SIZE = 224          # 统一输入尺寸
TOP_K = 10                # 检索返回前 K 个
SEED = 42                 # 随机种子，保证可复现
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# TODO 待办第 3 步之后填写：你实际使用的数据集名称与版本
DATASET_NAME = "TODO_填写数据集名称"

# TODO 待办第 7 步之后填写：划分清单文件名
SPLIT_FILE = "manifest_split.csv"
