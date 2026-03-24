"""
MNIST 手写数字分类的 CNN 模型架构

网络结构:
    Conv2d(1, 32, 3) -> ReLU -> MaxPool
    Conv2d(32, 64, 3) -> ReLU -> MaxPool
    Flatten -> FC(64*7*7, 128) -> ReLU -> Dropout -> FC(128, 10)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MNISTClassifier(nn.Module):
    """
    用于 MNIST 分类的紧凑型卷积神经网络。
    参数量控制在 50 万以内，适合 M1 Mac 8GB 内存运行。
    """

    def __init__(self, num_classes=10):
        super(MNISTClassifier, self).__init__()

        # 卷积层
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        # 池化层
        self.pool = nn.MaxPool2d(2, 2)

        # 全连接层
        # 经过两次 2x2 最大池化后: 28 -> 14 -> 7，特征图尺寸为 7x7
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

        # Dropout 正则化
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        """前向传播"""
        # 卷积块 1
        x = self.pool(F.relu(self.conv1(x)))
        # 卷积块 2
        x = self.pool(F.relu(self.conv2(x)))
        # 展平
        x = x.view(x.size(0), -1)
        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


def count_parameters(model):
    """统计模型的可训练参数总数"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = MNISTClassifier()
    print(f"模型架构:\n{model}")
    print(f"可训练参数总数: {count_parameters(model):,}")

    # 使用随机输入测试
    dummy = torch.randn(1, 1, 28, 28)
    output = model(dummy)
    print(f"输出形状: {output.shape}")
