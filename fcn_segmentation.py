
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

print("PyTorch 版本：", torch.__version__)
print("CUDA 是否可用：", torch.cuda.is_available())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备：", device)


# =========================
# 2. 读取 npy 数据集
# =========================
print("\n" + "=" * 50)
print("第二步：加载滑坡数据集")
print("=" * 50)

script_dir = os.path.dirname(os.path.abspath(__file__))
# 数据目录兜底：先找本目录 data，再找附加实验的 landslide_segmentation/data
_candidates = [
    os.path.join(script_dir, "data"),
    os.path.join(script_dir, "..", "landslide_segmentation", "data"),
]
data_dir = next((c for c in _candidates if os.path.isdir(c)), _candidates[0])
print("数据目录：", data_dir)


def load_npy(name):
    return np.load(os.path.join(data_dir, name))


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
    """自定义数据集：numpy 数组转 PyTorch 张量。"""

    def __init__(self, images, masks):
        self.images = images
        self.masks = masks

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # 图像 (H, W, 4) -> (4, H, W)，NHWC 转 NCHW
        img = self.images[idx].transpose(2, 0, 1).astype(np.float32)
        # 标签 (H, W, 1) -> (H, W)
        mask = self.masks[idx].squeeze(-1).astype(np.float32)
        return torch.from_numpy(img), torch.from_numpy(mask)


train_dataset = LandslideDataset(trainX, trainY)
val_dataset = LandslideDataset(valX, valY)
test_dataset = LandslideDataset(testX, testY)

batch_size = 16
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print("\nDataLoader 创建成功！")
images, masks = next(iter(train_loader))
print("一批图像尺寸：", images.shape)
print("一批标签尺寸：", masks.shape)


# =========================
# 3. 定义 FCN 模型
# =========================
print("\n" + "=" * 50)
print("第三步：创建 FCN 模型")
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


class FCN(nn.Module):
    """
    全卷积网络（FCN）：
    - 编码器：卷积 + 最大池化逐级下采样，提取高层特征；
    - 分类头：1×1 卷积在深层特征上逐像素预测；
    - 解码器：转置卷积（反卷积）逐级上采样，
      并与编码器浅层特征做跳级融合，最后恢复到原图尺寸。
    """

    def __init__(self, in_channels=4, num_classes=1):
        super().__init__()

        # 编码器（下采样）
        self.conv1 = ConvBlock(in_channels, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = ConvBlock(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = ConvBlock(64, 128)    # 跳级特征 skip3
        self.pool3 = nn.MaxPool2d(2)
        self.conv4 = ConvBlock(128, 256)   # 跳级特征 skip4
        self.pool4 = nn.MaxPool2d(2)
        self.conv5 = ConvBlock(256, 512)  # 瓶颈层

        # 分类头：1×1 卷积逐像素预测
        self.head = nn.Conv2d(512, 512, kernel_size=1)

        # 解码器（反卷积上采样 + 跳级融合）
        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.cat1 = ConvBlock(256 + 256, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.cat2 = ConvBlock(128 + 128, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up4 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)

        # 输出层：1×1 卷积，输出 1 通道滑坡概率图
        self.out = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x):
        # 编码器
        c1 = self.conv1(x)              # 128×128
        c2 = self.conv2(self.pool1(c1))  # 64×64
        c3 = self.conv3(self.pool2(c2))  # 32×32  skip3
        c4 = self.conv4(self.pool3(c3))  # 16×16  skip4
        c5 = self.conv5(self.pool4(c4))  # 8×8    瓶颈

        # 分类头
        h = self.head(c5)

        # 解码器：上采样并融合浅层特征
        h = self.up1(h)                              # 8 -> 16
        h = self.cat1(torch.cat([h, c4], dim=1))
        h = self.up2(h)                              # 16 -> 32
        h = self.cat2(torch.cat([h, c3], dim=1))
        h = self.up3(h)                              # 32 -> 64
        h = self.up4(h)                              # 64 -> 128

        return self.out(h)


model = FCN(in_channels=4, num_classes=1)
model = model.to(device)

print("FCN 模型创建成功！")
print("模型参数量：", sum(p.numel() for p in model.parameters()))


# =========================
# 4. 损失函数和优化器
# =========================
# 二值分割：带 sigmoid 的交叉熵损失
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("\n损失函数：BCEWithLogitsLoss（二值交叉熵）")
print("优化器：Adam，学习率 0.001")


# =========================
# 5. 计算 IoU（交并比）
# =========================
def compute_iou(pred, target, threshold=0.5):
    """计算批量平均 IoU。"""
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

        # 逐样本算 IoU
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
plt.plot(range(1, epochs + 1), train_loss_list, marker="o", label="训练损失")
plt.plot(range(1, epochs + 1), val_loss_list, marker="s", label="验证损失")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("损失曲线")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(range(1, epochs + 1), val_iou_list, marker="o", color="green", label="验证IoU")
plt.xlabel("Epoch")
plt.ylabel("IoU")
plt.title("验证集 IoU 曲线")
plt.legend()
plt.grid(True)

plt.tight_layout()
curves_path = os.path.join(script_dir, "training_curves.png")
plt.savefig(curves_path, dpi=150)
print("训练曲线已保存：", curves_path)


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
    # 原图（取前 3 通道 RGB 显示）
    rgb = images_np[i, :3].transpose(1, 2, 0)
    rgb = np.clip(rgb, 0, 1)

    gt = masks_np[i]
    pred = outputs[i] > 0.5

    plt.subplot(show_num, 3, i * 3 + 1)
    plt.imshow(rgb)
    plt.title("遥感影像")
    plt.axis("off")

    plt.subplot(show_num, 3, i * 3 + 2)
    plt.imshow(gt, cmap="gray")
    plt.title("真实滑坡标签")
    plt.axis("off")

    plt.subplot(show_num, 3, i * 3 + 3)
    plt.imshow(pred, cmap="gray")
    plt.title("模型预测结果")
    plt.axis("off")

plt.tight_layout()
result_path = os.path.join(script_dir, "segmentation_results.png")
plt.savefig(result_path, dpi=150)
print("分割结果图已保存：", result_path)


# =========================
# 10. 保存模型
# =========================
print("\n" + "=" * 50)
print("第七步：保存模型")
print("=" * 50)

weight_path = os.path.join(script_dir, "fcn_landslide.pth")
torch.save(model.state_dict(), weight_path)
print("模型保存成功：", weight_path)

# 重新加载验证
model_test = FCN(in_channels=4, num_classes=1)
model_test.load_state_dict(torch.load(weight_path, map_location=device))
model_test = model_test.to(device)
model_test.eval()
print("模型加载成功！")

print("\n" + "=" * 50)
print("实验全部完成！")
print("=" * 50)
