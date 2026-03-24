"""
MNIST 数据集的加载与预处理工具
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import config


def get_transforms():
    """
    获取 MNIST 数据集的预处理变换。
    将像素值归一化到标准分布范围。
    使用 MNIST 数据集的标准均值和标准差。
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    return transform


def get_train_loader(batch_size=None, shuffle=True):
    """
    创建 MNIST 训练集的 DataLoader。

    参数:
        batch_size: 批次大小（默认使用 config.BATCH_SIZE）
        shuffle: 是否打乱数据

    返回:
        训练数据的 DataLoader
    """
    if batch_size is None:
        batch_size = config.BATCH_SIZE

    transform = get_transforms()
    train_dataset = datasets.MNIST(
        root=config.DATA_DIR,
        train=True,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,   # M1 Mac 上使用 0 最安全
        pin_memory=False
    )

    return train_loader


def get_test_loader(batch_size=None):
    """
    创建 MNIST 测试集的 DataLoader。

    参数:
        batch_size: 批次大小（默认使用 config.BATCH_SIZE）

    返回:
        测试数据的 DataLoader
    """
    if batch_size is None:
        batch_size = config.BATCH_SIZE

    transform = get_transforms()
    test_dataset = datasets.MNIST(
        root=config.DATA_DIR,
        train=False,
        download=True,
        transform=transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    return test_loader
