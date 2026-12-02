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

# 数据集信息（2026-12-02 已确认）
# 主数据集：LookBench，Apache-2.0 许可，公开可直接下载，无需申请。
# 官方地址 https://huggingface.co/datasets/srpone/look-bench
# 国内镜像 https://hf-mirror.com/datasets/srpone/look-bench
# 选择理由：自带 query/gallery 划分和 item_ID 匹配标注，天然支持 Recall@K；
# 四个子集覆盖不同难度，正好支撑按差异条件分层的精细化实验。
DATASET_NAME = "LookBench"
DATASET_VERSION = "v20251201"
DATASET_LICENSE = "apache-2.0"

# 备用数据集：DeepFashion Consumer-to-shop。
# 注意：该数据集非商业用途，需签 Release Agreement 并用机构邮箱申请解压密码，
# 图片加密，不能立即拿到，因此不作为主数据集。
BACKUP_DATASET = "DeepFashion Consumer-to-shop (需申请，加密)"

# 使用的子集。real_studio_flat 最简单，先跑通；real_streetlook 最难，用于分层对照。
# 可选：real_studio_flat / aigen_studio / real_streetlook / aigen_streetlook
LOOKBENCH_CONFIG = "real_studio_flat"

# LookBench 官方文件路径（在 Hugging Face 镜像上）
LOOKBENCH_BASE_URL = "https://hf-mirror.com/datasets/srpone/look-bench/resolve/main/v20251201"
LOOKBENCH_FILES = {
    "real_studio_flat": {"query": "real_studio_flat/query.parquet",
                         "gallery": "real_studio_flat/gallery.parquet"},
    "aigen_studio": {"query": "aigen_studio/query.parquet",
                     "gallery": "aigen_studio/gallery.parquet"},
    "real_streetlook": {"query": "real_streetlook/query.parquet",
                        "gallery": "real_streetlook/gallery.parquet"},
    "aigen_streetlook": {"query": "aigen_streetlook/query.parquet",
                         "gallery": "aigen_streetlook/gallery.parquet"},
}

# 划分清单文件名。LookBench 自带 query/gallery 划分，
# 这里生成的清单是在 gallery 内部再按 item_ID 做互斥分组，供训练/验证使用。
SPLIT_FILE = "manifest_split.csv"
