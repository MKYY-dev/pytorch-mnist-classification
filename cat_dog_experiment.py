import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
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

# 自动选择设备（有GPU用GPU，没有用CPU）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备：", device)


# =========================
# 2. 数据集路径配置
# =========================
# 自动获取脚本所在目录，拼接数据集路径
script_dir = os.path.dirname(os.path.abspath(__file__))
data_root = os.path.join(script_dir, "data", "dc_2000")

train_dir = os.path.join(data_root, "train")
test_dir = os.path.join(data_root, "test")

print("脚本所在目录：", script_dir)
print("数据根目录：", data_root)

print("\n训练集目录：", train_dir)
print("测试集目录：", test_dir)


# =========================
# 3. 数据预处理和加载
# =========================
print("\n" + "=" * 50)
print("第二步：加载数据集")
print("=" * 50)

# 图片统一调整的大小
image_size = 128

# 训练集的数据增强（防止过拟合）
train_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.RandomHorizontalFlip(),  # 随机水平翻转
    transforms.RandomRotation(10),      # 随机旋转±10度
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],  # ImageNet的均值
        std=[0.229, 0.224, 0.225]    # ImageNet的标准差
    )
])

# 验证集和测试集不需要数据增强，只做归一化
val_test_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 先加载完整训练集
full_train_dataset = datasets.ImageFolder(
    root=train_dir,
    transform=train_transform
)

# 从训练集中拿出20%作为验证集
train_size = int(0.8 * len(full_train_dataset))
val_size = len(full_train_dataset) - train_size

train_dataset, val_dataset = random_split(
    full_train_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)  # 固定随机种子，保证每次划分一样
)

# 验证集用普通的transform（不用数据增强）
val_dataset.dataset.transform = val_test_transform

# 加载测试集
test_dataset = datasets.ImageFolder(
    root=test_dir,
    transform=val_test_transform
)

print("训练集数量：", len(train_dataset))
print("验证集数量：", len(val_dataset))
print("测试集数量：", len(test_dataset))
print("类别名称：", full_train_dataset.classes)
print("类别索引：", full_train_dataset.class_to_idx)

# 创建DataLoader
batch_size = 32

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False
)

print("\nDataLoader创建成功！")
images, labels = next(iter(train_loader))
print("这一批图片的尺寸：", images.shape)
print("这一批标签的尺寸：", labels.shape)


# =========================
# 4. 定义模型（使用预训练的ResNet18）
# =========================
print("\n" + "=" * 50)
print("第三步：创建模型")
print("=" * 50)

# 加载预训练的ResNet18模型
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# 冻结前面的卷积层（迁移学习）
for param in model.parameters():
    param.requires_grad = False

# 修改最后一层全连接层，改成二分类输出
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)

# 把模型放到GPU/CPU上
model = model.to(device)

print("ResNet18预训练模型加载成功！")
print("可训练参数数量：", sum(p.numel() for p in model.parameters() if p.requires_grad))


# =========================
# 5. 定义损失函数和优化器
# =========================
criterion = nn.CrossEntropyLoss()

# 只优化最后一层的参数（因为前面的冻结了）
optimizer = optim.Adam(
    model.fc.parameters(),
    lr=0.001
)

print("\n损失函数：交叉熵损失")
print("优化器：Adam")
print("学习率：0.001")


# =========================
# 6. 训练模型
# =========================
print("\n" + "=" * 50)
print("第四步：开始训练")
print("=" * 50)

epochs = 10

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
        # 把数据放到GPU/CPU上
        images = images.to(device)
        labels = labels.to(device)

        # 梯度清零
        optimizer.zero_grad()

        # 前向传播
        outputs = model(images)

        # 计算损失
        loss = criterion(outputs, labels)

        # 反向传播
        loss.backward()

        # 更新参数
        optimizer.step()

        # 统计
        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    # 计算这一轮的平均损失和准确率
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
# 7. 在测试集上评估模型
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

        # 保存所有预测结果用于混淆矩阵
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        # 保存错误的样本
        wrong = predicted != labels
        if wrong.any():
            wrong_idx = torch.where(wrong)[0]
            for idx in wrong_idx:
                wrong_images.append(images[idx].cpu())
                wrong_preds.append(predicted[idx].cpu().item())
                wrong_labels.append(labels[idx].cpu().item())

test_accuracy = 100 * test_correct / test_total

print(f"测试集准确率：{test_accuracy:.2f}%")
print(f"测试集总数：{test_total} 张")
print(f"正确预测：{test_correct} 张")
print(f"错误预测：{test_total - test_correct} 张")


# =========================
# 8. 绘制训练曲线
# =========================
print("\n" + "=" * 50)
print("第六步：可视化结果")
print("=" * 50)

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# Loss曲线
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), train_loss_list, marker='o', label='训练损失')
plt.plot(range(1, epochs + 1), val_loss_list, marker='s', label='验证损失')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('损失曲线')
plt.legend()
plt.grid(True)

# 准确率曲线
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
# 9. 绘制混淆矩阵
# =========================
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['猫', '狗'],
    yticklabels=['猫', '狗']
)
plt.xlabel('预测标签')
plt.ylabel('真实标签')
plt.title('混淆矩阵')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
print("混淆矩阵已保存：confusion_matrix.png")
plt.show()

# 打印分类报告
print("\n分类报告：")
print(classification_report(
    all_labels,
    all_preds,
    target_names=['猫', '狗']
))


# =========================
# 10. 收集正确和错误预测的样本
# =========================
correct_cat_images = []  # 预测正确的猫
correct_dog_images = []  # 预测正确的狗
wrong_images = []        # 预测错误的图片
wrong_preds = []         # 预测错误的预测标签
wrong_labels = []        # 预测错误的真实标签

model.eval()

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        for i in range(len(images)):
            true_label = labels[i].item()
            pred_label = predicted[i].item()

            # 预测正确的样本
            if true_label == pred_label:
                if true_label == 0 and len(correct_cat_images) < 3:
                    correct_cat_images.append((images[i].cpu(), true_label, pred_label))
                elif true_label == 1 and len(correct_dog_images) < 3:
                    correct_dog_images.append((images[i].cpu(), true_label, pred_label))
            # 预测错误的样本
            else:
                if len(wrong_images) < 4:
                    wrong_images.append(images[i].cpu())
                    wrong_preds.append(pred_label)
                    wrong_labels.append(true_label)

        # 收集够了就停止
        if (len(correct_cat_images) >= 3 and
            len(correct_dog_images) >= 3 and
            len(wrong_images) >= 2):
            break


# =========================
# 11. 显示样本预测结果（正确+错误）
# =========================
# 合并样本：3个正确猫 + 3个正确狗 + 错误样本
all_samples = correct_cat_images + correct_dog_images
for i in range(len(wrong_images)):
    all_samples.append((wrong_images[i], wrong_labels[i], wrong_preds[i]))

num_show = len(all_samples)

print(f"\n展示 {num_show} 个样本的预测结果：")
print(f"  - 正确预测的猫：{len(correct_cat_images)} 个")
print(f"  - 正确预测的狗：{len(correct_dog_images)} 个")
print(f"  - 错误预测：{len(wrong_images)} 个")

plt.figure(figsize=(15, 6))

for i in range(num_show):
    img, true_label, pred_label = all_samples[i]

    plt.subplot(2, 5, i + 1)

    # 反归一化，方便显示
    img_np = img.numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_np = std * img_np + mean
    img_np = np.clip(img_np, 0, 1)

    plt.imshow(img_np)

    true_name = '猫' if true_label == 0 else '狗'
    pred_name = '猫' if pred_label == 0 else '狗'
    result = '✓ 正确' if true_label == pred_label else '✗ 错误'

    plt.title(f'真实: {true_name}\n预测: {pred_name}\n{result}', fontsize=10)
    plt.axis('off')

plt.suptitle('样本预测结果展示（包含正确和错误）', fontsize=14)
plt.tight_layout()
plt.savefig('sample_predictions.png', dpi=150)
print("样本预测图片已保存：sample_predictions.png")
plt.show()

# 打印样本结果到控制台
print("\n样本预测详情：")
for i, (img, true_label, pred_label) in enumerate(all_samples):
    true_name = '猫' if true_label == 0 else '狗'
    pred_name = '猫' if pred_label == 0 else '狗'
    result = '正确' if true_label == pred_label else '错误'
    print(f"  样本{i+1}: 真实={true_name}, 预测={pred_name}, 结果={result}")


# =========================
# 11. 保存模型
# =========================
print("\n" + "=" * 50)
print("第七步：保存模型")
print("=" * 50)

torch.save(
    model.state_dict(),
    "cat_dog_model.pth"
)

print("模型保存成功：cat_dog_model.pth")


# =========================
# 12. 加载模型测试
# =========================
# 重新创建模型
model_test = models.resnet18(weights=None)
num_features = model_test.fc.in_features
model_test.fc = nn.Linear(num_features, 2)

# 加载保存的参数
model_test.load_state_dict(
    torch.load("cat_dog_model.pth", map_location=device)
)

model_test = model_test.to(device)
model_test.eval()

print("模型加载成功！")

print("\n" + "=" * 50)
print("实验全部完成！")
print("=" * 50)
