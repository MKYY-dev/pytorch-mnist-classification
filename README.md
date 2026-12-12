# 实验四　人脸检测中的图块分类

## 数据准备

将图块放入 data/face_data/ 下的 training_data 和 testing_data，各含 1（非人脸）和 faces（人脸）两个子目录。

## 实验方法

三层卷积网络对 64 × 64 图块做二分类，不输出位置框。使用 Adam，学习率为 0.001，批量为 64，训练 10 轮。

训练集和验证集由 random_split 划分，共用同一个数据集对象。给验证集设置预处理时，训练集的随机增强也被覆盖了。
## 运行方法

在 Python 3 环境中进入项目根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python face_classification.py
```

## 实验结果

8,267 张测试图块中，误报 66 张，漏判 102 张，分类准确率为 97.97%。

![training_curves](training_curves.png)

![confusion_matrix](confusion_matrix.png)
