# 实验五　DnCNN 图像去噪

## 数据准备

将 BSD300 图像放入 data/BSD300/BSD300/ 下的 train_image 和 test_image。

## 实验方法

17 层卷积网络预测噪声残差。使用均方误差和 Adam，学习率为 0.001，批量为 64，训练 12 轮。


## 运行方法

在 Python 3 环境中进入项目根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python dncnn_denoise.py
```

## 实验结果

平均 PSNR 从含噪图的 20.17 dB 降至去噪后的 19.87 dB。每轮验证也使用了测试集。

![denoising_results](denoising_results.png)

![training_curves](training_curves.png)
