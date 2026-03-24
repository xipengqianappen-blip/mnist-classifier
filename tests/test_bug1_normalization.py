"""
测试 Bug 1: 验证归一化参数是否正确

Bug 描述:
    utils/dataset.py 使用了错误的归一化参数 (0.5, 0.5)
    正确的 MNIST 归一化参数是 (0.1307, 0.3081)

验证方法:
    1. 检查 get_transforms() 返回的 Normalize 参数
    2. 验证归一化后的数据分布接近标准正态分布
"""

import torch
from torchvision import datasets, transforms
from utils.dataset import get_transforms


def test_normalization_parameters():
    """测试归一化参数是否为 MNIST 标准值"""
    print("=" * 60)
    print("测试 Bug 1: 归一化参数验证")
    print("=" * 60)
    
    transform = get_transforms()
    
    # 找到 Normalize 变换
    normalize_transform = None
    for t in transform.transforms:
        if isinstance(t, transforms.Normalize):
            normalize_transform = t
            break
    
    assert normalize_transform is not None, "未找到 Normalize 变换"
    
    mean = normalize_transform.mean
    std = normalize_transform.std
    
    print(f"当前归一化均值: {mean}")
    print(f"当前归一化标准差: {std}")
    
    expected_mean = 0.1307
    expected_std = 0.3081
    
    if isinstance(mean, (list, tuple)):
        actual_mean = mean[0]
        actual_std = std[0]
    else:
        actual_mean = mean.item() if hasattr(mean, 'item') else mean
        actual_std = std.item() if hasattr(std, 'item') else std
    
    mean_correct = abs(actual_mean - expected_mean) < 1e-4
    std_correct = abs(actual_std - expected_std) < 1e-4
    
    print(f"\n均值正确: {mean_correct} (期望: {expected_mean})")
    print(f"标准差正确: {std_correct} (期望: {expected_std})")
    
    assert mean_correct, f"均值错误: 期望 {expected_mean}, 实际 {actual_mean}"
    assert std_correct, f"标准差错误: 期望 {expected_std}, 实际 {actual_std}"
    
    print("\n✓ 测试通过: 归一化参数正确")
    print("=" * 60)


def test_normalized_distribution():
    """验证归一化后的数据分布"""
    print("\n测试归一化后的数据分布...")
    
    transform = get_transforms()
    dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    
    # 采样部分数据计算实际均值和标准差
    loader = torch.utils.data.DataLoader(dataset, batch_size=1000, shuffle=True)
    images, _ = next(iter(loader))
    
    actual_mean = images.mean().item()
    actual_std = images.std().item()
    
    print(f"归一化后数据的实际均值: {actual_mean:.4f}")
    print(f"归一化后数据的实际标准差: {actual_std:.4f}")
    
    # 归一化后均值应接近 0，标准差接近 1
    assert abs(actual_mean) < 0.1, f"均值偏离 0 过多: {actual_mean}"
    assert abs(actual_std - 1.0) < 0.2, f"标准差偏离 1 过多: {actual_std}"
    
    print("✓ 归一化后数据分布接近标准正态分布")


if __name__ == "__main__":
    test_normalization_parameters()
    test_normalized_distribution()
    print("\n所有测试通过!")
