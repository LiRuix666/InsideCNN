# InsideCNN

[在线体验](https://liruix666.github.io/InsideCNN/) · ResNet-18 与 ImageNet-1K 交互式可视化

在「网络探索」中点选特征图，逐项核对卷积乘积与残差相加。「全部通道」按编号列出首层池化和八个残差块的输出。各图独立缩放，颜色深浅仅适合在同一张图内比较。「网络结构」可查看卷积核，「分类依据」可切换目标类别。

首次访问下载约 55 MB。推理在浏览器本地完成，用户选择的图片不会上传。建议使用支持 WebAssembly SIMD 的新版浏览器。

## 本地运行

下载并解压仓库，在该目录运行 `python3 -m http.server 8000`，打开 http://localhost:8000/ 。模型由三个按序拼接的二进制文件组成，需使用 HTTP 服务加载。

## 来源

模型使用 [TorchVision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) 的 IMAGENET1K_V1 权重。样图来自 [PyTorch Hub](https://github.com/pytorch/hub/blob/master/images/dog.jpg) 和 [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html)。交互参考 [CNN Explainer](https://poloclub.github.io/cnn-explainer/)。D3.js、ONNX Runtime Web 和 TorchVision 的许可文本随仓库提供。
