import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns


# =========================
# 1. 检查 PyTorch 环境
# =========================
print("=" * 50)
print("第一步：检查环境")
print("=" * 50)

print("PyTorch版本：", torch.__version__)
print("CUDA是否可用：", torch.cuda.is_available())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备：", device)


# =========================
# 2. 数据预处理和加载
# =========================
print("\n" + "=" * 50)
print("第二步：加载CIFAR-10数据集")
print("=" * 50)

# CIFAR-10的类别名称
classes = ['飞机', '汽车', '鸟', '猫', '鹿', '狗', '青蛙', '马', '船', '卡车']

# 训练集的数据增强
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),  # 随机水平翻转
    transforms.RandomCrop(32, padding=4),  # 随机裁剪+四周补0
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 测试集不需要数据增强
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 自动下载CIFAR-10数据集
full_train_dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=train_transform
)

test_dataset = datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=test_transform
)

# 从训练集中拿出一部分作为验证集
train_size = int(0.9 * len(full_train_dataset))
val_size = len(full_train_dataset) - train_size

train_dataset, val_dataset = random_split(
    full_train_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

# 验证集用测试集的transform（不用数据增强）
val_dataset.dataset.transform = test_transform

print("训练集数量：", len(train_dataset))
print("验证集数量：", len(val_dataset))
print("测试集数量：", len(test_dataset))
print("类别：", classes)

# 创建DataLoader
batch_size = 64

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print("\nDataLoader创建成功！")
images, labels = next(iter(train_loader))
print("这一批图片的尺寸：", images.shape)
print("这一批标签的尺寸：", labels.shape)


# =========================
# 3. 定义CNN卷积神经网络模型
# =========================
print("\n" + "=" * 50)
print("第三步：创建CNN模型")
print("=" * 50)

class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CNN, self).__init__()

        # 卷积层1：输入3通道，输出32通道，卷积核3x3
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)  # 32x32 → 16x16

        # 卷积层2：输入32通道，输出64通道，卷积核3x3
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)  # 16x16 → 8x8

        # 全连接层
        self.fc1 = nn.Linear(64 * 8 * 8, 512)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        # 卷积块1
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        # 卷积块2
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接层
        x = self.fc1(x)
        x = self.relu3(x)
        x = self.fc2(x)

        return x


# 创建模型
model = CNN(num_classes=10)
model = model.to(device)

print("CNN模型创建成功！")
print("模型结构：")
print(model)     

# 测试一下输出尺寸
output = model(images.to(device))
print("模型输出尺寸：", output.shape)


# =========================
# 4. 损失函数和优化器
# =========================
criterion = nn.CrossEntropyLoss()

# 实验要求用SGD优化器
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9
)

print("\n损失函数：交叉熵损失")
print("优化器：SGD")
print("学习率：0.01")
print("动量：0.9")


# =========================
# 5. 训练模型
# =========================
print("\n" + "=" * 50)
print("第四步：开始训练")
print("=" * 50)

epochs = 15

train_loss_list = []
train_acc_list = []
val_loss_list = []
val_acc_list = []

for epoch in range(epochs):

    # ---------- 训练模式 ----------
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_loss = total_loss / len(train_loader)
    train_acc = 100 * correct / total

    train_loss_list.append(train_loss)
    train_acc_list.append(train_acc)


    # ---------- 验证模式 ----------
    model.eval()

    total_val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_loss = total_val_loss / len(val_loader)
    val_acc = 100 * val_correct / val_total

    val_loss_list.append(val_loss)
    val_acc_list.append(val_acc)

    print(
        f"第{epoch + 1:2d}/{epochs}轮 | "
        f"训练损失: {train_loss:.4f} | "
        f"训练准确率: {train_acc:.2f}% | "
        f"验证损失: {val_loss:.4f} | "
        f"验证准确率: {val_acc:.2f}%"
    )

print("\n训练完成！")


# =========================
# 6. 在测试集上评估模型
# =========================
print("\n" + "=" * 50)
print("第五步：测试集评估")
print("=" * 50)

model.eval()

test_correct = 0
test_total = 0
all_preds = []
all_labels = []
wrong_images = []
wrong_preds = []
wrong_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        test_total += labels.size(0)
        test_correct += (predicted == labels).sum().item()

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        wrong = predicted != labels
        if wrong.any():
            wrong_idx = torch.where(wrong)[0]
            for idx in wrong_idx:
                if len(wrong_images) < 10:
                    wrong_images.append(images[idx].cpu())
                    wrong_preds.append(predicted[idx].cpu().item())
                    wrong_labels.append(labels[idx].cpu().item())

test_accuracy = 100 * test_correct / test_total

print(f"测试集准确率：{test_accuracy:.2f}%")
print(f"测试集总数：{test_total} 张")
print(f"正确预测：{test_correct} 张")
print(f"错误预测：{test_total - test_correct} 张")


# =========================
# 7. 绘制训练曲线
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
plt.plot(range(1, epochs + 1), train_acc_list, marker='o', label='训练准确率')
plt.plot(range(1, epochs + 1), val_acc_list, marker='s', label='验证准确率')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('准确率曲线')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_curves.png', dpi=150)
print("训练曲线已保存：training_curves.png")
plt.show()


# =========================
# 8. 绘制混淆矩阵
# =========================
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=classes,
    yticklabels=classes
)
plt.xlabel('预测标签')
plt.ylabel('真实标签')
plt.title('混淆矩阵')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
print("混淆矩阵已保存：confusion_matrix.png")
plt.show()

print("\n分类报告：")
print(classification_report(
    all_labels,
    all_preds,
    target_names=classes
))


# =========================
# 9. 显示错误预测的图片
# =========================
num_show = min(8, len(wrong_images))

if num_show > 0:
    plt.figure(figsize=(12, 6))

    for i in range(num_show):
        plt.subplot(2, 4, i + 1)

        img = wrong_images[i].numpy().transpose((1, 2, 0))
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = std * img + mean
        img = np.clip(img, 0, 1)

        plt.imshow(img)

        true_name = classes[wrong_labels[i]]
        pred_name = classes[wrong_preds[i]]

        plt.title(f'真实: {true_name}\n预测: {pred_name}')
        plt.axis('off')

    plt.suptitle('错误预测的样本')
    plt.tight_layout()
    plt.savefig('wrong_predictions.png', dpi=150)
    print("错误预测图片已保存：wrong_predictions.png")
    plt.show()


# =========================
# 10. 保存模型
# =========================
print("\n" + "=" * 50)
print("第七步：保存模型")
print("=" * 50)

torch.save(
    model.state_dict(),
    "cifar10_model.pth"
)

print("模型保存成功：cifar10_model.pth")


# =========================
# 11. 加载模型测试
# =========================
model_test = CNN(num_classes=10)
model_test.load_state_dict(
    torch.load("cifar10_model.pth", map_location=device)
)
model_test = model_test.to(device)
model_test.eval()

print("模型加载成功！")

print("\n" + "=" * 50)
print("实验全部完成！")
print("=" * 50)
