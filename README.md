# 附加实验一　U-Net 滑坡图像语义分割

## 数据准备

将 HR-GLDD 预处理文件 trainX.npy、trainY.npy、valX.npy、valY.npy、testX.npy、testY.npy 放入 data/，影像与标签形状分别为 N×128×128×4 和 N×128×128×1。

## 实验方法

U-Net 进行像素级二分类。采用二值交叉熵与 Adam，学习率为 0.001，批量为 16，训练 15 轮。


## 运行方法

在 Python 3 环境中进入项目根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python landslide_unet.py
```

## 实验结果

测试集逐图平均 IoU 为 0.3738，全局精确率为 0.7455，召回率为 0.5351，F1 为 0.6230。

![training_curves](training_curves.png)

![segmentation_results](segmentation_results.png)
