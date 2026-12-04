# 面向电商的服装图像检索

计算机视觉导论课程项目，第 5 组。研究问题：数据预处理与特征表示对服装图像检索性能的影响。

## 数据集决定（2026-12-02）

主数据集改用 LookBench，原计划的 DeepFashion Consumer-to-shop 降为备选。原因是后者需签 Release Agreement、用机构邮箱申请解压密码、图片加密，无法立即拿到；LookBench 是 Apache-2.0 公开数据集，可直接下载，自带 query/gallery 划分和 item_ID 匹配标注，天然支持 Recall@K，四个子集正好支撑按差异条件分层的实验设计。官方地址 https://huggingface.co/datasets/srpone/look-bench，国内镜像地址写在 config.py 里。

## 这个仓库怎么用

代码和标注放在 Git 仓库里，跟着你走。原始大数据集不进仓库，放硬盘或网盘；平时实验只用小规模子集，子集可以放网盘，需要时下载到当前电脑。运行环境不装在本地，主环境是百度 AI Studio 的 PaddlePaddle Notebook 项目，打开 `notebooks/run_in_aistudio.ipynb` 即可，浏览器打开就能跑，不挑电脑。深度特征已改用 PaddlePaddle 实现，因为 AI Studio 的项目框架只有 PaddlePaddle，装不了 torch。`notebooks/run_in_colab.ipynb` 是旧版备份，暂未同步 Paddle 改动，先不要用。

## 目录说明

1. `code/` 是全部代码，按数字编号对应项目步骤，从 01 到 07 依次执行。
2. `data/raw/` 放原始数据，不进 Git。这一层数据大，放硬盘，只在抽取子集时才需要。
3. `data/subset/` 放工作子集，不进 Git。体积可控，可放网盘，实验都在这一层做。
4. `data/annotations/` 放标注和划分清单，是纯文本，进 Git。
5. `results/` 放实验结果的表格和图，进 Git。
6. `report/` 放报告草稿和答辩材料，进 Git。
7. `notebooks/run_in_aistudio.ipynb` 是当前云端运行入口；`notebooks/run_in_colab.ipynb` 是旧版备份，暂未同步 Paddle 改动。

## 数据三层策略

原始数据层体积最大，只存一份，放硬盘或网盘，不复制、不进 Git。工作子集层从原始数据抽取，几百到几千张图，压缩后几十到几百 MB，可放网盘，随时下载到任意电脑。标注层是文本，进 Git 跟着代码走。你平时 95% 的时间只接触后两层，遇到要重新抽子集才回到第一层。

## 快速开始

1. 在百度 AI Studio 创建 Notebook 项目（项目框架保持默认 PaddlePaddle），把仓库克隆进去。
2. 打开 `notebooks/run_in_aistudio.ipynb`，按 cell 顺序执行。先装依赖，再下载数据、抽子集、划分、跑基线。
3. 从 `code/01_data_inspect.py` 开始，按编号做，每一步的产物写进 `results/`。

## 代码文件与待办清单的对应关系

1. `01_data_inspect.py` 对应待办第 6 步，数据质量检查。
2. `02_make_subset.py` 对应待办第 3 步，从原始数据抽子集。
3. `03_split.py` 对应待办第 7 步，按商品 ID 分组划分。
4. `04_features.py` 对应待办第 9、10 步，传统特征与深度特征。
5. `05_retrieval.py` 对应待办第 11 步，余弦相似度 Top-K 检索。
6. `06_evaluate.py` 对应待办第 12 步，Recall@1/5/10。
7. `07_run_baseline.py` 对应待办第 13 步，串起整条流程跑基线。

## 注意事项

代码里的 `# TODO` 是需要你根据真实数据填写的地方，填完再运行。配置集中在 `config.py`，不要在每个脚本里写死路径。测试集一旦划分就冻结，不要反复调整；随机增强只作用于训练集。
