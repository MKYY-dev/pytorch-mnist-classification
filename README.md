# 实验八　FCN 滑坡语义分割

## 数据集

将 HR-GLDD 预处理文件 trainX.npy、trainY.npy、valX.npy、valY.npy、testX.npy、testY.npy 放入 data/。影像和掩膜尺寸分别为 N×128×128×4 和 N×128×128×1。训练、验证、测试分别为 1119、284、355 张。

## 模型与训练

卷积编码器、转置卷积与两处跳级拼接。Adam，学习率 0.001，批量 16，训练 15 轮。

## 运行方法

使用 Python 3，在当前目录执行以下命令。脚本会训练模型并保存权重。

```bash
python -m pip install -r requirements.txt
python fcn_segmentation.py
```

## 实验结果

测试集逐图平均 IoU 0.4364，全局像素精确率 0.7503，召回率 0.6202，F1 0.6791。

![训练曲线](training_curves.png)

![测试样例](segmentation_results.png)
