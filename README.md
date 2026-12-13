# CV-5 工业产品表面缺陷检测

使用 NEU-DET 图像类别标签做六分类。原始数据可从课程推荐的 NEU 数据页或 Kaggle 的 kaustubhdikshit/neu-surface-defect-database 下载，原始 ZIP 无需解压。

## 复现

```powershell
py -3 train.py path/to/neu.zip run
```

首次训练会下载 torchvision 的 ResNet-18 ImageNet 预训练权重。split.json 中 0、1、2 分别代表训练、验证、测试。results.json 保存每轮损失、测试指标和所选权重。模型仅覆盖六类已知缺陷。

## 训练工作台

工作台支持数据样例探索、分层划分、数据增强、线性头和两层 MLP 对比，以及两个独立的训练断点。安装依赖后，将 NEU 的原始 ZIP 保存为本目录的 neu.zip，或设置 CV5_DATA 为原始 ZIP 的绝对路径。然后运行：

```powershell
py -3 studio.py
```

浏览器打开 http://127.0.0.1:8767/ 。一次运行一组训练。点击暂停后，当前轮结束时保存断点。续训时，保持结构、划分、随机种子和增强设置一致，把总轮数设为大于已完成轮数。学习率和批大小可以调整。默认断点目录为 runs，可用 CV5_RUNS 设置其他目录。网页推理可选择作业权重或任一槽位最近完成轮次的权重。

## 小样本标注预算实验

运行 `py -3 few_shot.py path/to/neu.zip`。实验固定 split.json 中的验证和测试集合，比较每类 10、30、100 张训练图。few_shot_results.json 包含三个随机种子的结果、训练文件清单和混淆矩阵。

Windows 启动：解压后双击 Start-SteelDefect-Vision.cmd，服务就绪后会打开浏览器。首次缺少依赖时，先运行 py -3 -m pip install -r requirements.txt。推理使用随包权重，训练需另备 NEU 数据 ZIP。


## 开发流程

首页展示数据类别、增强预览与划分。选择模型后可查看网络结构。训练页每轮更新训练、验证、测试的准确率与交叉熵损失。自动模式优先使用可用的 CUDA GPU。
模型管理提供可续训的 PyTorch 断点与 TorchScript 导出。TorchScript 输出六类 logits，输入为 NCHW RGB 张量，尺寸按骨干选择：ResNet-50 和 ViT-Base 为 224 × 224，EfficientNet-B3 为 300 × 300，旧版 ResNet-18 为 160 × 160。像素缩放至 0–1，按 ImageNet 均值 [0.485, 0.456, 0.406]、标准差 [0.229, 0.224, 0.225] 归一化。
同一模型槽的最新断点逐轮更新。同一槽位和轮次的快照会被新训练覆盖，下载后可单独留存。


模型选择现支持 ResNet-50、EfficientNet-B3、ViT-Base / 16 和已有的 ResNet-18。三个新骨干首次训练时从 torchvision 下载 ImageNet 权重。断点保存所选架构、分类头和优化器状态，续训依赖相同的预训练骨干。TorchScript 文件包含骨干和分类头。已有实验指标对应 ResNet-18。

## CUDA GPU

网页「模型训练」的自动模式会优先使用 CUDA。Windows 项目可以单独安装 CUDA 版 PyTorch 和 torchvision：

    py -3 -m pip install --target .cuda-runtime --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision==0.26.0

双击启动器会优先读取同目录的 .cuda-runtime。请在模型训练页确认 CUDA 可用。压缩包不包含 CUDA 依赖。

新训练勾选数据增强后，每类补足 1,000 个训练条目，总计 6,000 个，验证和测试不做增强。训练页显示原始划分和每轮实际训练样本数。旧断点续训沿用原增强方式，如需使用 6,000 条预算请选择开始新训练。
