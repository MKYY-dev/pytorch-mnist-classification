# 实验三　CIFAR-10 多类别图像分类

## 数据准备

torchvision 自动下载 CIFAR-10 到 data/。训练和验证分别使用 45,000 和 5,000 张图像。

## 实验方法

两层卷积网络使用带动量的 SGD，学习率为 0.01，动量为 0.9，批量为 64，训练 15 轮。

训练集和验证集由 random_split 划分，共用同一个数据集对象。给验证集设置预处理时，训练集的随机增强也被覆盖了。
## 运行方法

在 Python 3 环境中进入项目根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python cifar10_experiment.py
```

## 实验结果

测试集 10,000 张图像中正确分类 7,293 张，准确率为 72.93%。

![training_curves](training_curves.png)

![confusion_matrix](confusion_matrix.png)
