"""
PyTorch 第一课：手写数字识别（MNIST）
===============================
训练一个神经网络识别手写数字
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time

# ─── 1. 检测 GPU ────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}\n")

# ─── 2. 准备数据 ─────────────────────────────────────────
# 把图片转成张量，并归一化到 [0,1]
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_data  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=1000, shuffle=False)

print(f"训练集: {len(train_data)} 张图片")
print(f"测试集: {len(test_data)} 张图片")
print(f"每张图片: 1×28×28（灰度图 28x28 像素）\n")

# ─── 3. 定义神经网络 ─────────────────────────────────────
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        # 两层全连接 + 一层输出
        self.fc1 = nn.Linear(28*28, 128)   # 输入层 → 隐藏层
        self.fc2 = nn.Linear(128, 64)       # 隐藏层 → 隐藏层
        self.fc3 = nn.Linear(64, 10)         # 隐藏层 → 输出层（10个数字）
        self.relu = nn.ReLU()               # 激活函数

    def forward(self, x):
        x = x.view(-1, 28*28)               # 把 28x28 展平成 784 维向量
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)                      # 输出10个数字的分数
        return x

model = Net().to(device)
print(f"网络结构:\n{model}\n")

# ─── 4. 训练 ─────────────────────────────────────────────
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 5
start = time.time()

for epoch in range(epochs):
    total_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 反向传播 + 优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs}, loss = {total_loss/len(train_loader):.4f}")

print(f"\n训练完成！用时 {time.time()-start:.1f}s\n")

# ─── 5. 测试 ─────────────────────────────────────────────
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"测试集准确率: {100 * correct / total:.2f}% ({correct}/{total})")

# ─── 6. 看看效果 ─────────────────────────────────────────
import matplotlib.pyplot as plt

# 拿几个测试集样本看看
images, labels = next(iter(test_loader))
images, labels = images.to(device), labels.to(device)
outputs = model(images)
_, predicted = torch.max(outputs, 1)

# 显示前 8 个结果
fig, axes = plt.subplots(2, 4, figsize=(10, 5))
for i, ax in enumerate(axes.flat):
    ax.imshow(images[i].cpu().squeeze(), cmap="gray")
    color = "green" if predicted[i] == labels[i] else "red"
    ax.set_title(f"预测: {predicted[i].item()} (真: {labels[i].item()})", color=color)
    ax.axis("off")
plt.tight_layout()
plt.savefig("deep-learning/mnist_result.png", dpi=150)
print(f"\n结果已保存到 deep-learning/mnist_result.png")
