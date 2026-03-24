"""
MNIST 分类器训练脚本

用法:
    python train.py
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim

import config
from models.cnn_model import MNISTClassifier
from utils.dataset import get_train_loader, get_test_loader


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """
    训练一个 epoch。

    参数:
        model: 神经网络模型
        train_loader: 训练数据的 DataLoader
        criterion: 损失函数
        optimizer: 优化器
        device: 训练设备
        epoch: 当前 epoch 编号

    返回:
        当前 epoch 的平均训练损失和准确率
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 统计
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        if (batch_idx + 1) % 100 == 0:
            print(f"  Epoch [{epoch+1}] 批次 [{batch_idx+1}/{len(train_loader)}] "
                  f"损失: {loss.item():.4f} 准确率: {100.*correct/total:.2f}%")

    avg_loss = running_loss / len(train_loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def validate(model, test_loader, criterion, device):
    """
    在测试集上验证模型性能。

    参数:
        model: 神经网络模型
        test_loader: 测试数据的 DataLoader
        criterion: 损失函数
        device: 设备

    返回:
        (平均损失, 准确率) 的元组
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    avg_loss = running_loss / len(test_loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def train():
    """主训练流程"""
    print("=" * 60)
    print("MNIST 手写数字分类器 - 训练")
    print("=" * 60)
    print(f"设备: {config.DEVICE}")
    print(f"训练轮数: {config.EPOCHS}")
    print(f"批次大小: {config.BATCH_SIZE}")
    print(f"学习率: {config.LEARNING_RATE}")
    print()

    # 加载数据
    train_loader = get_train_loader()
    test_loader = get_test_loader()
    print(f"训练样本数: {len(train_loader.dataset)}")
    print(f"测试样本数: {len(test_loader.dataset)}")
    print()

    # 构建模型
    model = MNISTClassifier(num_classes=config.NUM_CLASSES).to(config.DEVICE)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )

    # 训练循环
    best_acc = 0.0
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    for epoch in range(config.EPOCHS):
        start_time = time.time()

        # 训练
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, config.DEVICE, epoch
        )

        # 验证
        val_loss, val_acc = validate(
            model, test_loader, criterion, config.DEVICE
        )

        epoch_time = time.time() - start_time

        print(f"\nEpoch [{epoch+1}/{config.EPOCHS}] ({epoch_time:.1f}秒)")
        print(f"  训练损失: {train_loss:.4f} | 训练准确率: {train_acc:.2f}%")
        print(f"  验证损失: {val_loss:.4f} | 验证准确率: {val_acc:.2f}%")

        # 保存最优模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
            }, config.BEST_MODEL_PATH)
            print(f"  >> 最优模型已保存 (准确率: {val_acc:.2f}%)")

        print()

    print("=" * 60)
    print(f"训练完成！最佳验证准确率: {best_acc:.2f}%")
    print(f"模型保存路径: {config.BEST_MODEL_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    train()
