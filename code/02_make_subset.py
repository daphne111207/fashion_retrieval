"""待办第 3 步：从原始数据抽工作子集。

做什么：从硬盘上的原始数据里抽一小批图，放进 data/subset。
产出：data/subset 下的图片

为什么有这一步：原始数据很大，不适合放云盘和反复下载。
抽一个小子集就能做全部实验，需要换样本时再回来抽一次。
"""

import random
import shutil
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_RAW, DATA_SUBSET, SEED


def main():
    # TODO 填写：原始数据里图片放在哪个子目录
    raw_image_dir = DATA_RAW / "TODO_填写原始图片目录"

    # TODO 填写：每个商品抽多少张。先从小规模开始，比如每个商品 3 张。
    images_per_item = 3

    # TODO 填写：总共抽多少个商品。先试 200 个，跑通再扩。
    num_items = 200

    if not raw_image_dir.exists():
        print(f"原始数据目录不存在：{raw_image_dir}")
        print("把原始数据放到硬盘，并在 config.py 指向它，或修改上面的路径。")
        return

    rng = random.Random(SEED)

    # TODO 这里需要根据真实数据目录结构设计。
    # 常见情况是每个商品一个文件夹，下面放这个商品的若干张图。
    item_dirs = sorted([d for d in raw_image_dir.iterdir() if d.is_dir()])
    selected = rng.sample(item_dirs, min(num_items, len(item_dirs)))

    copied = 0
    for item_dir in selected:
        images = sorted(list(item_dir.glob("*.jpg")) + list(item_dir.glob("*.png")))
        chosen = rng.sample(images, min(images_per_item, len(images)))
        dest_dir = DATA_SUBSET / item_dir.name
        dest_dir.mkdir(parents=True, exist_ok=True)
        for img in chosen:
            shutil.copy2(img, dest_dir / img.name)
            copied += 1

    print(f"抽取商品 {len(selected)} 个，图片 {copied} 张")
    print(f"子集位置：{DATA_SUBSET}")
    print("下一步：把子集压缩成 zip 放网盘，任何电脑下载后都能跑实验。")


if __name__ == "__main__":
    main()
