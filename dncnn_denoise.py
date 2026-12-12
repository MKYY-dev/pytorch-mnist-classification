import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import matplotlib.pyplot as plt


# =========================
# 1. 检查环境
# =========================
print("=" * 50)
print("第一步：检查环境")
print("=" * 50)

print("PyTorch版本：", torch.__version__)
print("CUDA是否可用：", torch.cuda.is_available())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备：", device)


# =========================
# 2. 读取干净图片数据集
# =========================
print("\n" + "=" * 50)
print("第二步：加载BSD图片数据集")
print("=" * 50)

script_dir = os.path.dirname(os.path.abspath(__file__))
train_dir = os.path.join(script_dir, "data", "BSD300", "BSD300", "train_image")
test_dir = os.path.join(script_dir, "data", "BSD300", "BSD300", "test_image")

# 高斯噪声强度（像素值范围 0~1）
SIGMA = 25 / 255.0
PATCH_SIZE = 40


class DenoiseDataset(Dataset):
    """读取干净照片：训练集随机裁剪 patch，测试集保留整图"""

    def __init__(self, img_dir, patch_size=40, train=True):
        self.img_dir = img_dir
        self.patch_size = patch_size
        self.train = train
        self.files = [
            f for f in os.listdir(img_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.img_dir, self.files[idx])).convert("L")

        if self.train:
            # 训练时随机裁剪出 patch
            left = random.randint(0, img.width - self.patch_size)
            top = random.randint(0, img.height - self.patch_size)
            img = img.crop((left, top, left + self.patch_size, top + self.patch_size))

        arr = np.array(img).astype(np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0)


train_dataset = DenoiseDataset(train_dir, PATCH_SIZE, train=True)
test_dataset = DenoiseDataset(test_dir, PATCH_SIZE, train=False)

batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

print("训练集图片数：", len(train_dataset))
print("测试集图片数：", len(test_dataset))

clean = next(iter(train_loader))
print("一批干净 patch 尺寸：", clean.shape)


# =========================
# 3. 定义 DnCNN 模型
# =========================
print("\n" + "=" * 50)
print("第三步：创建DnCNN模型")
print("=" * 50)


class DnCNN(nn.Module):
    """DnCNN：17层卷积，残差学习预测噪声"""

    def __init__(self, in_channels=1, out_channels=1):
        super(DnCNN, self).__init__()

        layers = []
        # 第一层：卷积 + ReLU
        layers.append(nn.Conv2d(in_channels, 64, kernel_size=3, padding=1))
        layers.append(nn.ReLU(inplace=True))

        # 中间 15 层：卷积 + 批归一化 + ReLU
        for _ in range(15):
            layers.append(nn.Conv2d(64, 64, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(64))
            layers.append(nn.ReLU(inplace=True))

        # 最后一层：卷积，输出预测的噪声残差
        layers.append(nn.Conv2d(64, out_channels, kernel_size=3, padding=1))

        self.dncnn = nn.Sequential(*layers)

    def forward(self, x):
        return self.dncnn(x)


model = DnCNN(in_channels=1, out_channels=1)
model = model.to(device)

print("DnCNN模型创建成功！")
print("模型参数量：", sum(p.numel() for p in model.parameters()))


# =========================
# 4. 损失函数和优化器
# =========================
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("\n损失函数：MSE均方误差")
print("优化器：Adam，学习率 0.001")
print("噪声强度 sigma：25/255")


# =========================
# 5. 训练模型
# =========================
print("\n" + "=" * 50)
print("第四步：开始训练")
print("=" * 50)

epochs = 12

train_loss_list = []
val_loss_list = []

for epoch in range(epochs):

    # ---------- 训练 ----------
    model.train()
    total_loss = 0

    for clean in train_loader:
        clean = clean.to(device)

        # 现场叠加高斯噪声，含噪图 = 干净图 + 噪声
        noise = torch.randn_like(clean) * SIGMA
        noisy = clean + noise

        optimizer.zero_grad()
        pred_res = model(noisy)          # 网络预测的噪声残差
        loss = criterion(pred_res, noise)  # 让预测残差逼近真实噪声
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    train_loss = total_loss / len(train_loader)
    train_loss_list.append(train_loss)

    # ---------- 验证 ----------
    model.eval()
    total_val_loss = 0

    with torch.no_grad():
        for clean in test_loader:
            clean = clean.to(device)
            noise = torch.randn_like(clean) * SIGMA
            noisy = clean + noise
            pred_res = model(noisy)
            total_val_loss += criterion(pred_res, noise).item()

    val_loss = total_val_loss / len(test_loader)
    val_loss_list.append(val_loss)

    print(
        f"第{epoch + 1:2d}/{epochs}轮 | "
        f"训练损失: {train_loss:.4f} | "
        f"验证损失: {val_loss:.4f}"
    )

print("\n训练完成！")


# =========================
# 6. 测试集评估（PSNR）
# =========================
print("\n" + "=" * 50)
print("第五步：测试集评估")
print("=" * 50)


def compute_psnr(a, b):
    """计算两张 [0,1] 图片的 PSNR（dB）"""
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return 100.0
    return 10 * np.log10(1.0 / mse)


model.eval()
psnr_noisy_list = []
psnr_denoised_list = []

with torch.no_grad():
    for clean in test_loader:
        clean = clean.to(device)
        noise = torch.randn_like(clean) * SIGMA
        noisy = clean + noise

        pred_res = model(noisy)
        denoised = noisy - pred_res  # 去噪结果 = 含噪图 - 预测噪声

        psnr_noisy_list.append(compute_psnr(noisy.cpu().numpy(), clean.cpu().numpy()))
        psnr_denoised_list.append(compute_psnr(denoised.cpu().numpy(), clean.cpu().numpy()))

avg_psnr_noisy = np.mean(psnr_noisy_list)
avg_psnr_denoised = np.mean(psnr_denoised_list)

print(f"含噪图平均 PSNR：{avg_psnr_noisy:.2f} dB")
print(f"去噪后平均 PSNR：{avg_psnr_denoised:.2f} dB")
print(f"PSNR 提升：{avg_psnr_denoised - avg_psnr_noisy:.2f} dB")


# =========================
# 7. 绘制损失曲线
# =========================
print("\n" + "=" * 50)
print("第六步：可视化结果")
print("=" * 50)

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

plt.figure(figsize=(7, 5))
plt.plot(range(1, epochs + 1), train_loss_list, marker='o', label='训练损失')
plt.plot(range(1, epochs + 1), val_loss_list, marker='s', label='验证损失')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('训练与验证损失曲线')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('training_curves.png', dpi=150)
print("损失曲线已保存：training_curves.png")
plt.show()


# =========================
# 8. 展示去噪效果三联图
# =========================
model.eval()
show_num = 4

samples = []
with torch.no_grad():
    for clean in test_loader:
        clean = clean.to(device)
        noise = torch.randn_like(clean) * SIGMA
        noisy = clean + noise
        pred_res = model(noisy)
        denoised = noisy - pred_res
        samples.append((clean.cpu(), noisy.cpu(), denoised.cpu()))
        if len(samples) >= show_num:
            break

plt.figure(figsize=(12, 4 * show_num))

for i, (clean, noisy, denoised) in enumerate(samples):
    clean_np = clean.squeeze().numpy()
    noisy_np = noisy.squeeze().numpy()
    den_np = denoised.squeeze().numpy()

    plt.subplot(show_num, 3, i * 3 + 1)
    plt.imshow(noisy_np, cmap='gray')
    plt.title('含噪图像')
    plt.axis('off')

    plt.subplot(show_num, 3, i * 3 + 2)
    plt.imshow(den_np, cmap='gray')
    plt.title('DnCNN 去噪结果')
    plt.axis('off')

    plt.subplot(show_num, 3, i * 3 + 3)
    plt.imshow(clean_np, cmap='gray')
    plt.title('干净标签')
    plt.axis('off')

plt.tight_layout()
plt.savefig('denoising_results.png', dpi=150)
print("去噪结果图已保存：denoising_results.png")
plt.show()


# =========================
# 9. 保存和加载模型
# =========================
print("\n" + "=" * 50)
print("第七步：保存模型")
print("=" * 50)

torch.save(model.state_dict(), "dncnn_model.pth")
print("模型保存成功：dncnn_model.pth")

# 重新加载验证
model_test = DnCNN(in_channels=1, out_channels=1)
model_test.load_state_dict(
    torch.load("dncnn_model.pth", map_location=device, weights_only=False)
)
model_test = model_test.to(device)
model_test.eval()
print("模型加载成功！")

print("\n" + "=" * 50)
print("实验全部完成！")
print("=" * 50)
