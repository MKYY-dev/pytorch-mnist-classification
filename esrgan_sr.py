# -*- coding: utf-8 -*-
"""
实验六：ESRGAN 图像超分辨率重建
流程：读取 HR 标准测试图 -> 4x bicubic 下采样得到 LR -> ESRGAN 重建 SR ->
      与 bicubic 上采样基线对比，在 Y 通道计算 PSNR / SSIM，最后可视化四联对比图。
运行环境：Windows + CPU，Python 3.14 + PyTorch(CPU)
"""
import os
import glob
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ===================== 路径配置 =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(BASE_DIR, "pretrained", "ESRGAN_x4_official.pth")
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULT_DIR, exist_ok=True)

DEVICE = torch.device("cpu")
SCALE = 4


# ===================== 网络结构 =====================
class ResidualDenseBlock(nn.Module):
    """残差密集块（RDB）：5 层卷积密集连接，输出按 0.2 缩放后与输入残差相加。"""

    def __init__(self, channels=64, growth=32):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, growth, 3, 1, 1)
        self.conv2 = nn.Conv2d(channels + growth, growth, 3, 1, 1)
        self.conv3 = nn.Conv2d(channels + 2 * growth, growth, 3, 1, 1)
        self.conv4 = nn.Conv2d(channels + 3 * growth, growth, 3, 1, 1)
        self.conv5 = nn.Conv2d(channels + 4 * growth, channels, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        c1 = self.lrelu(self.conv1(x))
        c2 = self.lrelu(self.conv2(torch.cat([x, c1], dim=1)))
        c3 = self.lrelu(self.conv3(torch.cat([x, c1, c2], dim=1)))
        c4 = self.lrelu(self.conv4(torch.cat([x, c1, c2, c3], dim=1)))
        c5 = self.conv5(torch.cat([x, c1, c2, c3, c4], dim=1))
        return c5 * 0.2 + x


class RRDB(nn.Module):
    """残差中残差密集块（RRDB）：堆叠 3 个 RDB，整体再做一次 0.2 残差连接。"""

    def __init__(self, channels=64, growth=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(channels, growth)
        self.rdb2 = ResidualDenseBlock(channels, growth)
        self.rdb3 = ResidualDenseBlock(channels, growth)

    def forward(self, x):
        out = self.rdb3(self.rdb2(self.rdb1(x)))
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """ESRGAN 生成器：浅层卷积 + 23 个 RRDB 主干 + 主干残差 + 两次上采样 + 重建输出。"""

    def __init__(self, in_ch=3, out_ch=3, channels=64, growth=32,
                 num_block=23, scale=4):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(in_ch, channels, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(channels, growth) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv_hr = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv_last = nn.Conv2d(channels, out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        fea = self.conv_first(x)
        trunk = self.conv_body(self.body(fea))
        fea = fea + trunk  # 主干整体残差连接

        # 两次 2 倍最近邻上采样，累计放大 4 倍
        fea = self.lrelu(self.conv_up1(F.interpolate(fea, scale_factor=2, mode="nearest")))
        fea = self.lrelu(self.conv_up2(F.interpolate(fea, scale_factor=2, mode="nearest")))
        fea = self.lrelu(self.conv_hr(fea))
        out = self.conv_last(fea)
        return out


# ===================== 评价指标 =====================
def rgb_to_y(arr):
    """RGB(0~255, HxWx3) 转亮度通道 Y(0~255)，采用 BT.601 权重。"""
    return arr[..., 0] * 0.299 + arr[..., 1] * 0.587 + arr[..., 2] * 0.114


def calc_psnr(y_pred, y_gt):
    """在 Y 通道计算 PSNR(dB)，data_range=255。"""
    mse = np.mean((y_pred - y_gt) ** 2)
    if mse == 0:
        return 99.0
    return 10 * math.log10(255 ** 2 / mse)


def _gaussian_window(win=11, sigma=1.5):
    ax = np.arange(win) - win // 2
    g = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = np.outer(g, g)
    return torch.from_numpy(kernel).float().unsqueeze(0).unsqueeze(0)


def calc_ssim(y_pred, y_gt, win=11, sigma=1.5):
    """在 Y 通道计算 SSIM，11x11 高斯窗，标准 SSIM 公式。"""
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    k = _gaussian_window(win, sigma).to(DEVICE)

    a = torch.from_numpy(y_pred).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
    b = torch.from_numpy(y_gt).float().unsqueeze(0).unsqueeze(0).to(DEVICE)

    mu1 = F.conv2d(a, k, padding=win // 2)
    mu2 = F.conv2d(b, k, padding=win // 2)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2

    sigma1_sq = F.conv2d(a ** 2, k, padding=win // 2) - mu1_sq
    sigma2_sq = F.conv2d(b ** 2, k, padding=win // 2) - mu2_sq
    sigma12 = F.conv2d(a * b, k, padding=win // 2) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean().item()


# ===================== 图像辅助 =====================
def pil_to_tensor(img):
    """PIL(RGB) -> 1xCxHxW tensor，取值 0~1。"""
    arr = np.asarray(img).astype(np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return t.to(DEVICE)


def tensor_to_pil(t):
    """1xCxHxW tensor(0~1) -> PIL(RGB)。"""
    arr = t.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((arr * 255).round().astype(np.uint8))


def crop_to_multiple(img, factor=4):
    """把宽高裁成 factor 的整数倍，避免下采样再上采样后尺寸对不齐。"""
    w, h = img.size
    w -= w % factor
    h -= h % factor
    return img.crop((0, 0, w, h))


# ===================== 主流程 =====================
def main():
    print("=" * 60)
    print("实验六：ESRGAN 图像超分辨率重建")
    print(f"运行设备：{DEVICE}，放大倍数：{SCALE}x")

    # 1. 构建模型并加载预训练权重
    model = RRDBNet(scale=SCALE).to(DEVICE)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Build `RRDBNet_x4` model successfully. 参数量：{param_count:,}")

    checkpoint = torch.load(WEIGHTS_PATH, map_location=DEVICE)
    state_dict = checkpoint["params"] if "params" in checkpoint else checkpoint
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"Load weights successfully: {os.path.abspath(WEIGHTS_PATH)}")
    if missing:
        print(f"  未匹配(缺失)键数量：{len(missing)}")
    if unexpected:
        print(f"  多余键数量：{len(unexpected)}")

    model.eval()

    # 2. 逐数据集评测
    summary = {}
    for dataset in ["Set5", "Set14"]:
        img_paths = sorted(glob.glob(os.path.join(DATA_DIR, dataset, "*.png")))
        print("-" * 60)
        print(f"数据集：{dataset}（{len(img_paths)} 张）")
        print(f"{'图像':<16}{'Bicubic PSNR':>14}{'Bicubic SSIM':>14}"
              f"{'ESRGAN PSNR':>14}{'ESRGAN SSIM':>14}")

        bic_psnr, bic_ssim, esr_psnr, esr_ssim = [], [], [], []
        records = []
        for p in img_paths:
            name = os.path.splitext(os.path.basename(p))[0]
            hr = Image.open(p).convert("RGB")
            hr = crop_to_multiple(hr, SCALE)
            w, h = hr.size

            # 4x bicubic 下采样得到低清图 LR
            lr = hr.resize((w // SCALE, h // SCALE), Image.BICUBIC)
            # bicubic 直接上采样作为传统插值基线
            bic = lr.resize((w, h), Image.BICUBIC)

            # ESRGAN 超分重建
            with torch.no_grad():
                sr_tensor = model(pil_to_tensor(lr))
            sr = tensor_to_pil(sr_tensor)

            # 统一在 Y 通道算指标
            hr_y = rgb_to_y(np.asarray(hr).astype(np.float64))
            bic_y = rgb_to_y(np.asarray(bic).astype(np.float64))
            sr_y = rgb_to_y(np.asarray(sr).astype(np.float64))

            bp, bs = calc_psnr(bic_y, hr_y), calc_ssim(bic_y, hr_y)
            ep, es = calc_psnr(sr_y, hr_y), calc_ssim(sr_y, hr_y)

            bic_psnr.append(bp); bic_ssim.append(bs)
            esr_psnr.append(ep); esr_ssim.append(es)
            records.append((name, lr, bic, sr, hr))

            print(f"{name:<16}{bp:>14.2f}{bs:>14.4f}{ep:>14.2f}{es:>14.4f}")

        avg = {
            "bic_psnr": float(np.mean(bic_psnr)),
            "bic_ssim": float(np.mean(bic_ssim)),
            "esr_psnr": float(np.mean(esr_psnr)),
            "esr_ssim": float(np.mean(esr_ssim)),
        }
        summary[dataset] = avg
        print(f"{'平均':<16}{avg['bic_psnr']:>14.2f}{avg['bic_ssim']:>14.4f}"
              f"{avg['esr_psnr']:>14.2f}{avg['esr_ssim']:>14.4f}")

        # 3. 保存该数据集的四联对比可视化（前 3 张）
        vis_rows = records[:3]
        fig, axes = plt.subplots(len(vis_rows), 4, figsize=(13, 3.4 * len(vis_rows)))
        if len(vis_rows) == 1:
            axes = axes[None, :]
        titles = ["LR Input", "Bicubic", "ESRGAN", "HR Reference"]
        for r, (name, lr, bic, sr, hr) in enumerate(vis_rows):
            show_lr = lr.resize(hr.size, Image.BICUBIC)  # 仅为同格展示放大
            imgs = [show_lr, bic, sr, hr]
            for c, (ax, im, t) in enumerate(zip(axes[r], imgs, titles)):
                ax.imshow(im)
                ax.set_title(t if r == 0 else "", fontsize=10)
                ax.axis("off")
            axes[r, 0].set_ylabel(name, fontsize=10)
        fig.tight_layout()
        vis_path = os.path.join(RESULT_DIR, f"comparison_{dataset}.png")
        fig.savefig(vis_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"对比图已保存：{vis_path}")

    # 4. 汇总打印
    print("=" * 60)
    print("汇总（Y 通道，PSNR 单位 dB）：")
    for dataset, avg in summary.items():
        print(f"{dataset}: Bicubic {avg['bic_psnr']:.2f} dB / {avg['bic_ssim']:.4f} | "
              f"ESRGAN {avg['esr_psnr']:.2f} dB / {avg['esr_ssim']:.4f}")

    # 5. 保存指标文本，便于报告引用
    with open(os.path.join(RESULT_DIR, "metrics.txt"), "w", encoding="utf-8") as f:
        for dataset, avg in summary.items():
            f.write(f"{dataset}\tBicubic_PSNR={avg['bic_psnr']:.2f}\t"
                    f"Bicubic_SSIM={avg['bic_ssim']:.4f}\t"
                    f"ESRGAN_PSNR={avg['esr_psnr']:.2f}\t"
                    f"ESRGAN_SSIM={avg['esr_ssim']:.4f}\n")
    print("指标已保存：results/metrics.txt")


if __name__ == "__main__":
    main()
