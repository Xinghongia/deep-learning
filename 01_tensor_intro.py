"""
PyTorch 入门第一课：张量（Tensor）
=================================
Tensor = 多维数组，可以理解为"能跑在GPU上的NumPy数组"
"""

import torch

# ─── 1. 创建张量 ─────────────────────────────────────────
print("═══ 创建张量 ═══")

# 从列表创建
a = torch.tensor([[1, 2, 3], [4, 5, 6]])
print(f"从列表创建:\n{a}\n shape: {a.shape}\n")

b =torch.tensor(10)
print(f"标量张量:\n{b}\n shape: {b.shape}\n type: {type(b)}\n")


# 全零 / 全一
z = torch.zeros(2, 3)
o = torch.ones(2, 3)
print(f"全零:\n{z}")
print(f"全一:\n{o}\n")

# 指定数据类型
b = torch.tensor([1.5, 2.5, 3.5], dtype=torch.float32)
print(f"指定dtype: {b}, dtype: {b.dtype}\n")

# 序列张量（等差数列）
ar = torch.arange(0, 10, 2)  # 从0到10，步长2
lin = torch.linspace(0, 1, 5)  # 从0到1均匀取5个数
print(f"arange(0, 10, 2): {ar}")
print(f"linspace(0, 1, 5): {lin}\n")

# 随机张量（不同分布）
r1 = torch.rand(2, 3)    # 均匀分布 [0,1)
r2 = torch.randn(2, 3)   # 标准正态分布（均值0，方差1）
r3 = torch.randint(0, 10, (2, 3))  # 随机整数 [0,10)
print(f"rand（均匀分布）:\n{r1}")
print(f"randn（正态分布）:\n{r2}")
print(f"randint(0,10):\n{r3}\n")

# ─── 2. 张量运算 ─────────────────────────────────────────
print("═══ 张量运算 ═══")

# 逐元素运算（对应位置相加/乘）
x = torch.tensor([1, 2, 3])
y = torch.tensor([4, 5, 6])
print(f"逐元素加: {x + y}")
print(f"逐元素乘: {x * y}")

# 矩阵乘法（深度学习最核心的运算）
# 两个二维矩阵相乘: [m×n] @ [n×p] = [m×p]
a = torch.tensor([[1, 2], [3, 4]])    # 2×2
b = torch.tensor([[5, 6], [7, 8]])    # 2×2
c = torch.matmul(a, b)                # 等价于 a @ b
print(f"\n矩阵乘法 a @ b:\n{a} @\n{b} =\n{c}")

# 批量矩阵乘法（实际项目天天用）
# 一批 3 个样本，每个是 2×4 的矩阵
batch = torch.randn(3, 2, 4)
weight = torch.randn(4, 3)
out = torch.matmul(batch, weight)     # [3,2,4] @ [4,3] → [3,2,3]
print(f"\n批量矩阵乘法: {batch.shape} @ {weight.shape} → {out.shape}")

# 广播机制（不同形状自动扩展计算）
base = torch.tensor([[1], [2], [3], [4]])  # 4×1
add = torch.tensor([10, 20, 30])            # 1×3
result = base + add                         # 4×1 + 1×3 → 4×3
print(f"\n广播机制:")
print(f"  {base.shape} + {add.shape} → {result.shape}")
print(f"  4×1  +  1×3  →  4×3（自动扩展到相同形状再相加）")

# 沿指定维度归约
m = torch.arange(12).reshape(3, 4)
print(f"\n沿维度归约:")
print(f"  矩阵:\n{m}")
print(f"  按行求和（dim=0）: {m.sum(dim=0)}")  # 每一列求和
print(f"  按列求和（dim=1）: {m.sum(dim=1)}")  # 每一行求和
print(f"  全局均值: {m.float().mean():.2f}")

# ─── 3. 形状操作 ─────────────────────────────────────────
print("═══ 形状操作 ═══")

m = torch.arange(12)  # [0,1,2,...,11]
print(f"原始: {m}, shape: {m.shape}")

# reshape / view — 变形（view要求内存连续，reshape自适应）
r1 = m.reshape(3, 4)
r2 = m.view(3, 4)
print(f"reshape(3,4):\n{r1}")
print(f"view(3,4)  :\n{r2}")

# transpose / permute — 交换维度
# transpose: 交换两个指定维度
# permute:  自由排列所有维度
t = m.reshape(3, 4).transpose(0, 1)     # 3×4 → 4×3
print(f"\ntranspose(0,1) 3×4→4×3:\n{t}")

img = torch.randn(3, 28, 28)             # 模拟图片 [C, H, W]
p = img.permute(1, 2, 0)                 # [C,H,W] → [H,W,C]
print(f"permute  [C,H,W]→[H,W,C]: {img.shape} → {p.shape}")

# squeeze / unsqueeze — 压缩/展开维度
x = torch.randn(1, 3, 1, 28)             # 维度1的位置是多余的
print(f"\nsqueeze/unsqueeze:")
print(f"  原始: {x.shape}")
print(f"  squeeze(0): {x.squeeze(0).shape}")    # 去掉第0维
print(f"  squeeze(2): {x.squeeze(2).shape}")    # 去掉第2维
print(f"  squeeze():  {x.squeeze().shape}")     # 去掉所有长度为1的维
print(f"  unsqueeze(0): {torch.randn(3).unsqueeze(0).shape}")  # 加一维

# ─── 4. NumPy 互转 ──────────────────────────────────────
print("═══ NumPy 互转 ═══")

import numpy as np

np_arr = np.array([1, 2, 3])
torch_arr = torch.from_numpy(np_arr)
print(f"NumPy → Torch: {torch_arr}")

back_to_np = torch_arr.numpy()
print(f"Torch → NumPy: {back_to_np}")
print("（注意：两者共享内存，修改一个会影响另一个）\n")

# ─── 5. 自动求导（Autograd）—— 核心中的核心 ──────────────
print("═══ 自动求导（Autograd） ═══")
print("让 PyTorch 自动算导数/梯度，不用自己推微积分")

# 创建一个需要求导的张量
w = torch.tensor([2.0], requires_grad=True)
print(f"参数 w = {w.item()}")

# 定义函数: y = w^2 + 2w + 1
y = w**2 + 2*w + 1

# 求导: dy/dw = 2w + 2, 当 w=2 时 dy/dw = 6
y.backward()

print(f"函数 y = w^2 + 2w + 1")
print(f"当 w = {w.item()}")
print(f"y = {y.item()}")
print(f"dy/dw = 2w + 2 = {w.grad.item()} ← PyTorch自动算的！✓\n")

# ─── 6. 实际例子：线性回归 ──────────────────────────────
print("═══ 实战：线性回归 ═══")
print("让模型自己学会 y = 3x + 1\n")

# 生成数据
torch.manual_seed(42)
x_data = torch.linspace(0, 10, 100).reshape(-1, 1)  # 100个点
true_w, true_b = 3.0, 1.0
y_data = true_w * x_data + true_b + torch.randn_like(x_data) * 0.5  # 加噪声

# 定义模型参数（随机初始化）
w = torch.randn(1, requires_grad=True)
b = torch.randn(1, requires_grad=True)

# 超参数
lr = 0.01  # 学习率
epochs = 500

for epoch in range(epochs):
    # 前向传播：预测
    y_pred = x_data * w + b

    # 计算损失（均方误差）
    loss = ((y_pred - y_data) ** 2).mean()

    # 反向传播：自动算梯度
    loss.backward()

    # 更新参数（梯度下降）
    with torch.no_grad():
        w -= lr * w.grad 
        b -= lr * b.grad 
        w.grad.zero_()
        b.grad.zero_()

    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch+1:3d}, loss = {loss.item():.6f}")

print(f"\n学习结果: y = {w.item():.4f}x + {b.item():.4f}")
print(f"真实答案: y = 3x + 1")
