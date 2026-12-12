# 实验六　ESRGAN 四倍图像超分辨率重建

## 数据准备

将高清 PNG 放入 data/Set5 和 data/Set14，预训练参数放在 pretrained/ESRGAN_x4_official.pth。

## 实验方法

使用预训练 RRDBNet 进行四倍超分辨率推理，在亮度通道上与双三次插值比较。


## 运行方法

在 Python 3 环境中进入项目根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python esrgan_sr.py
```

## 实验结果

Set5 的 PSNR 和 SSIM 分别为 29.06 dB 和 0.8406，Set14 的结果为 24.81 dB 和 0.6864。
