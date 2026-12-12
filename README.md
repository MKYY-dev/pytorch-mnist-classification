# 实验二　猫狗图像分类

## 数据准备

将图片按类别放入 data/dc_2000/train/ 和 data/dc_2000/test/。首次运行需下载 ResNet-18 预训练参数。

## 实验方法

冻结 ResNet-18 主干参数，训练二分类全连接层。Adam 学习率为 0.001，批量为 32，训练 10 轮。

训练集和验证集由 random_split 划分，共用同一个数据集对象。给验证集设置预处理时，训练集的随机增强也被覆盖了。
## 运行方法

在 Python 3 环境中进入项目根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python cat_dog_experiment.py
```

## 实验结果

测试集 1,000 张图像中正确分类 915 张，准确率为 91.50%。

![training_curves](training_curves.png)

![confusion_matrix](confusion_matrix.png)
