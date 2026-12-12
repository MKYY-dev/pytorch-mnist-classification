import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score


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
# 2. 读取 npy 数据集
# =========================
print("\n" + "=" * 50)
print("第二步：加载滑坡数据集")
print("=" * 50)

script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, "data")


def load_npy(name):
    return np.load(os.path.join(data_dir, name))


# 读取六组数据
trainX = load_npy("trainX.npy")
trainY = load_npy("trainY.npy")
valX = load_npy("valX.npy")
valY = load_npy("valY.npy")
testX = load_npy("testX.npy")
testY = load_npy("testY.npy")

print("训练集：", trainX.shape, trainY.shape)
print("验证集：", valX.shape, valY.shape)
print("测试集：", testX.shape, testY.shape)


class LandslideDataset(Dataset):
    """自定义数据集：读取numpy数组，转成PyTorch张量"""

    def __init__(self, images, masks):
        self.images = images
        self.masks = masks

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # 图像：(H, W, 4) -> (4, H, W)，NHWC转NCHW
        img = self.images[idx].transpose(2, 0, 1).astype(np.float32)
        # 标签：(H, W, 1) -> (H, W)
        mask = self.masks[idx].squeeze(-1).astype(np.float32)

        return torch.from_numpy(img), torch.from_numpy(mask)


train_dataset = LandslideDataset(trainX, trainY)
val_dataset = LandslideDataset(valX, valY)
test_dataset = LandslideDataset(testX, testY)

batch_size = 16

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print("\nDataLoader创建成功！")
images, masks = next(iter(train_loader))
print("一批图像尺寸：", images.shape)
print("一批标签尺寸：", masks.shape)


# =========================
# 3. 定义 U-Net 模型
# =========================
print("\n" + "=" * 50)
print("第三步：创建U-Net模型")
print("=" * 50)


class DoubleConv(nn.Module):
    """U-Net里的基础块：两次卷积 + ReLU"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """下采样：最大池化 + 双卷积"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    """上采样：转置卷积 + 拼接跳跃连接 + 双卷积"""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # 把编码器对应层的特征图拼接过来（跳跃连接）
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=4, num_classes=1):
        super().__init__()

        # 编码器（下采样）
        self.inc = DoubleConv(in_channels, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)

        # 瓶颈层
        self.bottleneck = DoubleConv(256, 512)

        # 解码器（上采样）
        self.up1 = Up(512, 128, 256)
        self.up2 = Up(256, 64, 128)
        self.up3 = Up(128, 32, 64)

        # 输出层：输出1通道（滑坡概率）
        self.out_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        # 编码器
        x1 = self.inc(x)      # 128x128, 32
        x2 = self.down1(x1)   # 64x64, 64
        x3 = self.down2(x2)   # 32x32, 128
        x4 = self.down3(x3)   # 16x16, 256

        # 瓶颈
        x5 = self.bottleneck(x4)  # 16x16, 512

        # 解码器 + 跳跃连接
        x = self.up1(x5, x3)  # 32x32
        x = self.up2(x, x2)   # 64x64
        x = self.up3(x, x1)   # 128x128

        return self.out_conv(x)


model = UNet(in_channels=4, num_classes=1)
model = model.to(device)

print("U-Net模型创建成功！")
print("模型参数量：", sum(p.numel() for p in model.parameters()))


# =========================
# 4. 损失函数和优化器
# =========================
# 二值分割：带sigmoid的交叉熵损失
criterion = nn.BCEWithLogitsLoss()

optimizer = optim.Adam(model.parameters(), lr=0.001)

print("\n损失函数：BCEWithLogitsLoss（二值交叉熵）")
print("优化器：Adam，学习率 0.001")


# =========================
# 5. 计算 IoU（交并比）
# =========================
def compute_iou(pred, target, threshold=0.5):
    """计算批量平均IoU"""
    pred = (pred > threshold).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    if union == 0:
        return 1.0
    return (intersection / union).item()


# =========================
# 6. 训练模型
# =========================
print("\n" + "=" * 50)
print("第四步：开始训练")
print("=" * 50)

epochs = 15

train_loss_list = []
val_loss_list = []
val_iou_list = []

for epoch in range(epochs):

    # ---------- 训练 ----------
    model.train()
    total_loss = 0

    for images, masks in train_loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs.squeeze(1), masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    train_loss = total_loss / len(train_loader)
    train_loss_list.append(train_loss)

    # ---------- 验证 ----------
    model.eval()
    total_val_loss = 0
    total_iou = 0

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images).squeeze(1)
            loss = criterion(outputs, masks)
            total_val_loss += loss.item()

            pred = torch.sigmoid(outputs)
            total_iou += compute_iou(pred, masks)

    val_loss = total_val_loss / len(val_loader)
    val_iou = total_iou / len(val_loader)

    val_loss_list.append(val_loss)
    val_iou_list.append(val_iou)

    print(
        f"第{epoch + 1:2d}/{epochs}轮 | "
        f"训练损失: {train_loss:.4f} | "
        f"验证损失: {val_loss:.4f} | "
        f"验证IoU: {val_iou:.4f}"
    )

print("\n训练完成！")


# =========================
# 7. 测试集评估
# =========================
print("\n" + "=" * 50)
print("第五步：测试集评估")
print("=" * 50)

model.eval()

all_pred = []
all_target = []
test_iou_list = []

with torch.no_grad():
    for images, masks in test_loader:
        images = images.to(device)
        masks = masks.to(device)

        outputs = torch.sigmoid(model(images).squeeze(1))
        pred = (outputs > 0.5).cpu().numpy().flatten()
        target = masks.cpu().numpy().flatten()

        all_pred.extend(pred)
        all_target.extend(target)

        # 逐样本算IoU
        for i in range(len(masks)):
            p = outputs[i].cpu().numpy() > 0.5
            t = masks[i].cpu().numpy() > 0.5
            inter = (p & t).sum()
            union = p.sum() + t.sum() - inter
            test_iou_list.append(1.0 if union == 0 else inter / union)

all_pred = np.array(all_pred).astype(int)
all_target = np.array(all_target).astype(int)

test_iou = np.mean(test_iou_list)
precision = precision_score(all_target, all_pred)
recall = recall_score(all_target, all_pred)
f1 = f1_score(all_target, all_pred)

print(f"测试集平均 IoU：{test_iou:.4f}")
print(f"精确率 Precision：{precision:.4f}")
print(f"召回率 Recall：{recall:.4f}")
print(f"F1 分数：{f1:.4f}")


# =========================
# 8. 绘制训练曲线
# =========================
print("\n" + "=" * 50)
print("第六步：可视化结果")
print("=" * 50)

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), train_loss_list, marker='o', label='训练损失')
plt.plot(range(1, epochs + 1), val_loss_list, marker='s', label='验证损失')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('损失曲线')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(range(1, epochs + 1), val_iou_list, marker='o', color='green', label='验证IoU')
plt.xlabel('Epoch')
plt.ylabel('IoU')
plt.title('验证集 IoU 曲线')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_curves.png', dpi=150)
print("训练曲线已保存：training_curves.png")
plt.show()


# =========================
# 9. 展示测试样本分割结果
# =========================
model.eval()
show_num = 4

with torch.no_grad():
    images, masks = next(iter(test_loader))
    images = images.to(device)
    outputs = torch.sigmoid(model(images).squeeze(1)).cpu().numpy()
    images_np = images.cpu().numpy()
    masks_np = masks.cpu().numpy()

plt.figure(figsize=(12, 10))

for i in range(show_num):
    # 原图（取前3通道RGB显示）
    rgb = images_np[i, :3].transpose(1, 2, 0)
    rgb = np.clip(rgb, 0, 1)

    # 真实标签
    gt = masks_np[i]

    # 预测掩膜
    pred = outputs[i] > 0.5

    plt.subplot(show_num, 3, i * 3 + 1)
    plt.imshow(rgb)
    plt.title('遥感影像')
    plt.axis('off')

    plt.subplot(show_num, 3, i * 3 + 2)
    plt.imshow(gt, cmap='gray')
    plt.title('真实滑坡标签')
    plt.axis('off')

    plt.subplot(show_num, 3, i * 3 + 3)
    plt.imshow(pred, cmap='gray')
    plt.title('模型预测结果')
    plt.axis('off')

plt.tight_layout()
plt.savefig('segmentation_results.png', dpi=150)
print("分割结果图已保存：segmentation_results.png")
plt.show()


# =========================
# 10. 保存模型
# =========================
print("\n" + "=" * 50)
print("第七步：保存模型")
print("=" * 50)

torch.save(model.state_dict(), "landslide_unet.pth")
print("模型保存成功：landslide_unet.pth")

# 重新加载验证
model_test = UNet(in_channels=4, num_classes=1)
model_test.load_state_dict(torch.load("landslide_unet.pth", map_location=device))
model_test = model_test.to(device)
model_test.eval()
print("模型加载成功！")

print("\n" + "=" * 50)
print("实验全部完成！")
print("=" * 50)
