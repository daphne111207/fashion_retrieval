# 百度 AI Studio 上手说明

这份说明写给零基础使用者，目标是在 AI Studio 上把项目代码跑起来。不需要 Google 账号，不需要在本地装环境，手机号注册百度账号即可。

## 一、注册和进入

1. 浏览器打开 `aistudio.baidu.com`，用百度账号登录。没有百度账号就用手机号注册，国内可直接完成。
2. 首页左下角"我的控制台"区域点"项目"，进入项目列表页。
3. 在项目列表页右上角点"创建项目"，弹出"创建 Notebook"对话框。
4. 项目名称填"服装检索"或任意名字。
5. IDE 选 JupyterLab，不要选 VS Code。
6. Notebook 版本保持默认的 BML Codelab 即可。
7. 数据集配置、模型配置两项不用动，直接跳过。
8. 展开"高级配置"，确认算力选免费的基础版。第一次只验证数据和小规模特征，CPU 够用，后面跑深度特征再切 GPU。项目框架保持默认的 PaddlePaddle 即可，这个页面没有 PyTorch 选项，我们也不用装 torch，深度特征已改用 PaddlePaddle 实现。
9. 点"创建"。

## 二、把 notebook 放进项目

注意：AI Studio 的文件上传不支持 `.ipynb` 格式，直接上传会报错。用 git 克隆的方式把仓库拉进来，不要用上传按钮。

1. 项目创建好后点"进入"，打开系统自带的 `main.ipynb`。
2. 在这个空白 notebook 里新建一个 cell，运行下面这行命令：

```
!git clone https://github.com/daphne111207/fashion_retrieval.git
```

3. 运行完会在左侧文件栏看到 `fashion_retrieval` 文件夹。展开它，进入 `notebooks` 目录。
4. 双击里面的 `run_in_aistudio.ipynb` 打开，这是我们要跑的 notebook。
5. 打开后从最上面的 cell 开始逐个运行。notebook 里的克隆步骤已经改成"仓库已存在就跳过"，不会重复克隆报错。

## 三、按顺序运行

notebook 里的 cell 从第一个往下依次点运行，每个 cell 左边的播放按钮点一下，等出现结果再点下一个。中间多了一步「第 2.5 步」，用来快速验证 Paddle 版 ResNet-50 能不能加载，第一次会下载权重，建议跑一下。

几个关键 cell 说明：

1. 第 0 步检测 Python 版本。如果打印"版本满足要求"就往下走；如果提示版本过低，先停下来告诉我。
2. 第 1 步克隆仓库。AI Studio 默认工作目录是 `/home/aistudio`，notebook 会把代码克隆到 `/home/aistudio/fashion_retrieval`。如果 git clone 失败，先检查网络。
3. 第 2 步装依赖。AI Studio 默认用清华 pip 源，很快。这里只补装 pyarrow、opencv、scikit-learn、scikit-image、pillow、tqdm，不装 torch。最后会打印 pyarrow、opencv、sklearn、paddle 的版本号和 paddle 的 CUDA 编译支持情况。
4. 第 3 步下载数据并验证字段，这是最关键的一步。会先打印"识别到的匹配字段"和"全部字段"，再打印一行"关键验证：查询 300 条，某字段在 gallery 前 3000 条里能找到的 = X"。字段名会自动识别，不用管它叫 item_ID 还是 item_id。这个 X 不是 0 才能继续；如果是 0，把输出发我，说明标注对应方式和我们假设的不一样，需要改代码。
5. 第 4 步抽图，可能要几分钟，因为要从 parquet 里解码出图片文件。
6. 第 6 步跑基线，第一次会由 PaddlePaddle 下载 ImageNet 预训练 ResNet-50 权重（约 100MB，视网络而定），耐心等。

## 四、要发给我什么

跑完后把这三样发我：

1. 第 2 步打印的版本号，尤其是 paddle 版本和 CUDA 编译支持情况。
2. 第 3 步的关键验证数字 X。
3. 第 6 步最后打印的 Recall@1/5/10 数字，以及 `results/baseline.csv` 的内容。

任何一步报红，把报错信息复制给我，不用自己调。

## 五、结果怎么保存

AI Studio 的项目文件会随项目自动保存。notebook 最后有一个 git push 的 cell，需要 GitHub 的 Personal Access Token 才能推上去——如果卡在这一步，跳过就行，把结果发我，我这边帮你推。

## 六、常见问题

git clone 失败：可以退而求其次，在 GitHub 仓库页面下载 zip，上传到 AI Studio 的 work 目录解压，然后把 notebook 里的克隆 cell 改成解压命令。

pip 装不上某个包：AI Studio 默认用清华源，绝大多数包都能装。个别装不上的，在包名后加 `-i https://pypi.org/simple` 试官方源。

Python 版本低于 3.9：创建新项目时显式选择 Python 3.9 以上的环境。如果平台只有旧版，告诉我，我改代码兼容。

运行中断：AI Studio 的免费算力有每日时长限制，基础版 CPU 不限时。如果环境被回收，重新进入项目后要从第 2 步重新装依赖，已下载的数据文件还在。
