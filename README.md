# 附加实验二　红外与可见光图像融合

## 数据集

脚本生成 96 对训练、24 对验证和 32 对测试样本。参考图为两路输入的等权平均。

## 模型与训练

借鉴 SeAFusion 的轻量双分支演示模型，未加入语义分割监督。Adam，学习率 0.001，批量 8，训练 10 轮。

## 运行方法

使用 Python 3，在当前目录执行以下命令。脚本会训练模型并保存权重。

```bash
python -m pip install -r requirements.txt
python seafusion_fusion.py
```

## 实验结果

合成测试集平均 PSNR 29.7094 dB。该数值表示与合成参考图的接近程度，不能用于评价真实 MSRS 场景。

![训练曲线](training_curves.png)

![测试样例](fusion_results.png)
