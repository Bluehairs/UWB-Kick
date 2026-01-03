import numpy as np
import tkinter as tk
from tkinter import filedialog
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LeakyReLU, Flatten
from tensorflow.keras.optimizers import Adam

# 初始化Tkinter
root = tk.Tk()
root.withdraw()

# 函数：验证二分类标签
def validate_labels(labels):
    unique = np.unique(labels)
    if set(unique) <= {0, 1}:
        return True
    print(f"错误：发现无效标签值 {unique}，必须为0和1")
    return False

# 用户选择训练数据文件
print("请选择训练数据文件（.npy）...")
X_path = filedialog.askopenfilename(title="选择训练数据", filetypes=[("NPY files", "*.npy")])
X_train = np.load(X_path)

# 用户选择标签文件
print("请选择标签文件（.npy）...")
y_path = filedialog.askopenfilename(title="选择标签数据", filetypes=[("NPY files", "*.npy")])
y_train = np.load(y_path)

# 验证数据一致性
if X_train.shape[0] != y_train.shape[0]:
    raise ValueError(f"数据量不匹配：输入数据有{X_train.shape[0]}个样本，但标签有{y_train.shape[0]}个")

if not validate_labels(y_train):
    raise SystemExit("程序终止：标签验证失败")

# 显示加载信息
print("\n数据加载成功！")
print(f"训练数据形状：{X_train.shape} (样本数×时间步×特征)")
print(f"标签数据形状：{y_train.shape}")
print(f"标签分布：0={np.sum(y_train==0)}个, 1={np.sum(y_train==1)}个")

# 创建模型
model = Sequential([
    Flatten(input_shape=(8, 4)),  # 自动处理8×4输入
    Dense(150),                   # 隐藏层
    LeakyReLU(alpha=0.3),         # 激活层
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# 训练模型
print("\n开始训练...")
history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)

# 提取参数
print("\n模型参数提取：")
for i, layer in enumerate(model.layers):
    if isinstance(layer, Dense):  # 只处理Dense层
        weights, biases = layer.get_weights()
        print(f"\n层 {i+1} ({layer.name}):")
        print(f"权重矩阵形状：{weights.shape}")
        print(f"偏置向量形状：{biases.shape}")
        print(f"权重示例值：{weights[0, 0]:.4f}...{weights[-1, -1]:.4f}")
        print(f"偏置示例值：{biases[0]:.4f}...{biases[-1]:.4f}")

# 保存参数选项
save_choice = input("\n是否保存参数到CSV文件？(y/n): ")
if save_choice.lower() == 'y':
    for i, layer in enumerate(model.layers):
        if isinstance(layer, Dense):
            weights, biases = layer.get_weights()
            np.savetxt(f"layer_{i+1}_weights.csv", weights, delimiter=",", fmt="%.6f")
            np.savetxt(f"layer_{i+1}_biases.csv", biases, delimiter=",", fmt="%.6f")
    print("参数已保存为CSV文件")