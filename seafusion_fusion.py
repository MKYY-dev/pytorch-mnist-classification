import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# =========================
# 1. 检查环境
# =========================
print("=" * 50)
print("第一步：检查环境")
print("=" * 50)

print("PyTorch 版本：", torch.__version__)
print("CUDA 是否可用：", torch.cuda.is_available())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备：", device)


# =========================
# 2. 构造成对演示样本（红外 / 可见光 / 参考融合图）
# =========================
print("\n" + "=" * 50)
print("第二步：构造红外-可见光成对演示数据集")
print("=" * 50)

IMG_SIZE = 128
SEED = 42
rng = np.random.default_rng(SEED)


def make_pair():
    """生成一对配准的可见光图、红外图，以及加权参考融合图。"""
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]

    # 可见光：低频渐变 + 随机纹理斑块 + 细条纹 + 噪声，偏纹理细节
    vi = 0.25 + 0.15 * np.sin(xx / 18.0) + 0.10 * np.cos(yy / 22.0)
    for _ in range(6):
        cx, cy = rng.integers(20, IMG_SIZE - 20, 2)
        r = rng.uniform(10, 28)
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
        vi[mask] += rng.uniform(0.10, 0.30)
    vi += 0.05 * np.sin(xx / 4.0)
    vi += rng.normal(0, 0.02, vi.shape)

    # 红外：暗背景 + 若干高斯热斑，突出高温目标
    ir = np.full((IMG_SIZE, IMG_SIZE), 0.08)
    for _ in range(int(rng.integers(2, 5))):
        cx, cy = rng.integers(20, IMG_SIZE - 20, 2)
        sx, sy = rng.uniform(6, 14, 2)
        g = np.exp(-(((xx - cx) ** 2) / (2 * sx ** 2) + ((yy - cy) ** 2) / (2 * sy ** 2)))
        ir += 0.70 * g
    ir += rng.normal(0, 0.01, ir.shape)

    # 参考融合图：两路加权（演示监督目标）
    ref = 0.5 * ir + 0.5 * vi
    vi = np.clip(vi, 0, 1).astype(np.float32)
    ir = np.clip(ir, 0, 1).astype(np.float32)
    ref = np.clip(ref, 0, 1).astype(np.float32)
    return ir, vi, ref


def make_dataset(n):
    irs, vis, refs = [], [], []
    for _ in range(n):
        ir, vi, ref = make_pair()
        irs.append(ir)
        vis.append(vi)
        refs.append(ref)
    # 整理成 (N, 1, H, W)
    irs = np.stack(irs)[:, None, :, :]
    vis = np.stack(vis)[:, None, :, :]
    refs = np.stack(refs)[:, None, :, :]
    return irs, vis, refs


train_ir, train_vi, train_ref = make_dataset(96)
val_ir, val_vi, val_ref = make_dataset(24)
test_ir, test_vi, test_ref = make_dataset(32)

print("训练集：", train_ir.shape, train_vi.shape, train_ref.shape)
print("验证集：", val_ir.shape, val_vi.shape, val_ref.shape)
print("测试集：", test_ir.shape, test_vi.shape, test_ref.shape)


class FusionDataset(Dataset):
    def __init__(self, ir, vi, ref):
        self.ir = ir
        self.vi = vi
        self.ref = ref

    def __len__(self):
        return len(self.ir)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.ir[idx]),
            torch.from_numpy(self.vi[idx]),
            torch.from_numpy(self.ref[idx]),
        )


batch_size = 8
train_loader = DataLoader(
    FusionDataset(train_ir, train_vi, train_ref), batch_size=batch_size, shuffle=True
)
val_loader = DataLoader(
    FusionDataset(val_ir, val_vi, val_ref), batch_size=batch_size, shuffle=False
)
test_loader = DataLoader(
    FusionDataset(test_ir, test_vi, test_ref), batch_size=batch_size, shuffle=False
)

batch_ir, batch_vi, batch_ref = next(iter(train_loader))
print("一批红外尺寸：", batch_ir.shape)
print("一批可见光尺寸：", batch_vi.shape)
print("一批参考融合尺寸：", batch_ref.shape)


# =========================
# 3. 定义双分支融合网络（SeAFusion 轻量演示版）
# =========================
print("\n" + "=" * 50)
print("第三步：创建融合模型")
print("=" * 50)


class ConvBlock(nn.Module):
    """卷积块：两次 3×3 卷积 + BN + ReLU。"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SeAFusionLite(nn.Module):
    """
    双分支红外/可见光融合网络：
    - 红外分支、可见光分支各自编码提特征；
    - 拼接后卷积融合；
    - 重建头输出单通道融合图。
    """

    def __init__(self):
        super().__init__()
        self.ir_enc1 = ConvBlock(1, 16)
        self.ir_enc2 = ConvBlock(16, 32)
        self.vi_enc1 = ConvBlock(1, 16)
        self.vi_enc2 = ConvBlock(16, 32)
        self.fuse = ConvBlock(64, 32)
        self.decode = nn.Sequential(
            ConvBlock(32, 16),
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
        )

    def forward(self, ir, vi):
        fi = self.ir_enc2(self.ir_enc1(ir))
        fv = self.vi_enc2(self.vi_enc1(vi))
        f = torch.cat([fi, fv], dim=1)
        f = self.fuse(f)
        out = self.decode(f)
        return out


model = SeAFusionLite().to(device)
print("融合模型创建成功！")
print("模型参数量：", sum(p.numel() for p in model.parameters()))


# =========================
# 4. 损失函数和优化器
# =========================
criterion_l1 = nn.L1Loss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("\n损失函数：内容 L1 损失 + 梯度（边缘保持）损失")
print("优化器：Adam，学习率 0.001")


def gradient(x):
    """对批量图像求水平、垂直方向差分。"""
    dx = x[:, :, :, 1:] - x[:, :, :, :-1]
    dy = x[:, :, 1:, :] - x[:, :, :-1, :]
    return dx, dy


# =========================
# 5. 训练模型
# =========================
print("\n" + "=" * 50)
print("第四步：开始训练")
print("=" * 50)

epochs = 10
train_loss_list, val_loss_list, val_psnr_list = [], [], []

for epoch in range(epochs):
    # ---------- 训练 ----------
    model.train()
    total_loss = 0.0
    for ir, vi, ref in train_loader:
        ir, vi, ref = ir.to(device), vi.to(device), ref.to(device)
        optimizer.zero_grad()
        out = model(ir, vi)

        loss_l1 = criterion_l1(out, ref)
        gx_o, gy_o = gradient(out)
        gx_r, gy_r = gradient(ref)
        loss_grad = F.l1_loss(gx_o, gx_r) + F.l1_loss(gy_o, gy_r)
        loss = loss_l1 + 0.5 * loss_grad

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    train_loss = total_loss / len(train_loader)
    train_loss_list.append(train_loss)

    # ---------- 验证 ----------
    model.eval()
    v_loss = 0.0
    v_psnr = []
    with torch.no_grad():
        for ir, vi, ref in val_loader:
            ir, vi, ref = ir.to(device), vi.to(device), ref.to(device)
            out = model(ir, vi)

            loss_l1 = criterion_l1(out, ref)
            gx_o, gy_o = gradient(out)
            gx_r, gy_r = gradient(ref)
            loss_grad = F.l1_loss(gx_o, gx_r) + F.l1_loss(gy_o, gy_r)
            v_loss += (loss_l1 + 0.5 * loss_grad).item()

            for i in range(len(ref)):
                mse = F.mse_loss(out[i], ref[i]).item()
                v_psnr.append(100.0 if mse <= 1e-10 else 10 * np.log10(1.0 / mse))

    val_loss = v_loss / len(val_loader)
    val_psnr = float(np.mean(v_psnr))
    val_loss_list.append(val_loss)
    val_psnr_list.append(val_psnr)

    print(
        f"第{epoch + 1:2d}/{epochs}轮 | "
        f"训练损失: {train_loss:.4f} | "
        f"验证损失: {val_loss:.4f} | "
        f"验证PSNR: {val_psnr:.4f}"
    )

print("\n训练完成！")


# =========================
# 6. 测试集评估
# =========================
print("\n" + "=" * 50)
print("第五步：测试集评估")
print("=" * 50)


def psnr_np(a, b):
    mse = np.mean((a - b) ** 2)
    return 100.0 if mse <= 1e-10 else 10 * np.log10(1.0 / mse)


def fusion_metrics(img):
    """无参考融合指标：标准差 SD、信息熵 EN、空间频率 SF、平均梯度 AG。"""
    sd = float(np.std(img))

    hist, _ = np.histogram(img, bins=256, range=(0, 1))
    p = hist / hist.sum()
    p = p[p > 0]
    en = float(-(p * np.log2(p)).sum())

    rf = np.sqrt(np.mean((img[1:, :] - img[:-1, :]) ** 2))
    cf = np.sqrt(np.mean((img[:, 1:] - img[:, :-1]) ** 2))
    sf = float(np.sqrt(rf ** 2 + cf ** 2))

    gx = np.diff(img, axis=1)
    gy = np.diff(img, axis=0)
    gx = gx[:-1, :]
    gy = gy[:, :-1]
    ag = float(np.mean(np.sqrt((gx ** 2 + gy ** 2) / 2)))
    return sd, en, sf, ag


model.eval()
psnr_list, sd_list, en_list, sf_list, ag_list = [], [], [], [], []

with torch.no_grad():
    for ir, vi, ref in test_loader:
        ir, vi, ref = ir.to(device), vi.to(device), ref.to(device)
        out = model(ir, vi).cpu().numpy()
        ref_np = ref.cpu().numpy()
        for i in range(len(ref_np)):
            o = out[i, 0]
            r = ref_np[i, 0]
            psnr_list.append(psnr_np(o, r))
            sd, en, sf, ag = fusion_metrics(o)
            sd_list.append(sd)
            en_list.append(en)
            sf_list.append(sf)
            ag_list.append(ag)

print(f"测试集 PSNR：{np.mean(psnr_list):.4f}")
print(f"融合图标准差 SD：{np.mean(sd_list):.4f}")
print(f"信息熵 EN：{np.mean(en_list):.4f}")
print(f"空间频率 SF：{np.mean(sf_list):.4f}")
print(f"平均梯度 AG：{np.mean(ag_list):.4f}")


# =========================
# 7. 可视化结果
# =========================
print("\n" + "=" * 50)
print("第六步：可视化结果")
print("=" * 50)

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

script_dir = os.path.dirname(os.path.abspath(__file__))

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), train_loss_list, marker="o", label="训练损失")
plt.plot(range(1, epochs + 1), val_loss_list, marker="s", label="验证损失")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("损失曲线")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(range(1, epochs + 1), val_psnr_list, marker="o", color="green", label="验证PSNR")
plt.xlabel("Epoch")
plt.ylabel("PSNR(dB)")
plt.title("验证集 PSNR 曲线")
plt.legend()
plt.grid(True)

plt.tight_layout()
curves_path = os.path.join(script_dir, "training_curves.png")
plt.savefig(curves_path, dpi=150)
print("训练曲线已保存：", curves_path)

# 典型样本对比图
model.eval()
show_num = 4
with torch.no_grad():
    ir, vi, ref = next(iter(test_loader))
    ir, vi = ir.to(device), vi.to(device)
    out = model(ir, vi).cpu().numpy()
    ir_np = ir.cpu().numpy()
    vi_np = vi.cpu().numpy()

plt.figure(figsize=(12, 10))
for i in range(show_num):
    plt.subplot(show_num, 3, i * 3 + 1)
    plt.imshow(ir_np[i, 0], cmap="gray")
    plt.title("红外图像")
    plt.axis("off")

    plt.subplot(show_num, 3, i * 3 + 2)
    plt.imshow(vi_np[i, 0], cmap="gray")
    plt.title("可见光图像")
    plt.axis("off")

    plt.subplot(show_num, 3, i * 3 + 3)
    plt.imshow(out[i, 0], cmap="gray")
    plt.title("融合结果")
    plt.axis("off")

plt.tight_layout()
result_path = os.path.join(script_dir, "fusion_results.png")
plt.savefig(result_path, dpi=150)
print("融合结果图已保存：", result_path)


# =========================
# 8. 保存模型
# =========================
print("\n" + "=" * 50)
print("第七步：保存模型")
print("=" * 50)

weight_path = os.path.join(script_dir, "seafusion_fusion.pth")
torch.save(model.state_dict(), weight_path)
print("模型保存成功：", weight_path)

# 重新加载验证
model_test = SeAFusionLite()
model_test.load_state_dict(torch.load(weight_path, map_location=device))
model_test = model_test.to(device)
model_test.eval()
print("模型加载成功！")

print("\n" + "=" * 50)
print("实验全部完成！")
print("=" * 50)
