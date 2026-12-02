# 百度 AI Studio 上手说明

这份说明写给零基础使用者，目标是在 AI Studio 上把项目代码跑起来。不需要 Google 账号，不需要在本地装环境，手机号注册百度账号即可。

## 一、注册和进入

1. 浏览器打开 `aistudio.baidu.com`，用百度账号登录。没有百度账号就用手机号注册，国内可直接完成。
2. 登录后点右上角"创建项目"，选"Notebook"类型。
3. 项目名随便起，比如"服装检索"。运行环境选 Python 3.9 或更高版本；GPU 可以先选基础版（免费），因为第一次只验证数据和小规模特征，CPU 够用，后面跑深度特征再切 GPU。

## 二、上传 notebook

1. 项目创建好后点"进入"。
2. 在左侧文件栏找到上传按钮（一个向上的箭头图标），把 `notebooks/run_in_aistudio.ipynb` 这个文件传上去。
3. 上传后在左侧双击打开它。

## 三、按顺序运行

notebook 里有 20 个 cell，从第一个往下依次点运行。每个 cell 左边的播放按钮点一下，等出现结果再点下一个。

几个关键 cell 说明：

1. 第 0 步检测 Python 版本。如果打印"版本满足要求"就往下走；如果提示版本过低，先停下来告诉我。
2. 第 1 步克隆仓库。AI Studio 默认工作目录是 `/home/aistudio`，notebook 会把代码克隆到 `/home/aistudio/fashion_retrieval`。如果 git clone 失败，先检查网络。
3. 第 2 步装依赖。AI Studio 默认用清华 pip 源，很快。最后会打印 pyarrow、opencv、sklearn、torch 的版本号和 GPU 是否可用。
4. 第 3 步下载数据并验证字段，这是最关键的一步。会打印一行"关键验证：查询 300 条，item_ID 在 gallery 前 3000 条里能找到的 = X"。这个 X 不是 0 才能继续；如果是 0，把输出发我，说明标注对应方式和我们假设的不一样，需要改代码。
5. 第 4 步抽图，可能要几分钟，因为要从 parquet 里解码出图片文件。
6. 第 6 步跑基线，第一次会下载 ResNet-50 权重约 100MB，耐心等。

## 四、要发给我什么

跑完后把这三样发我：

1. 第 2 步打印的版本号，尤其是 torch 和 GPU 是否可用。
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
