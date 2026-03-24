"""
测试文件1: 验证 utils/dataset.py 的归一化参数是否正确

Bug说明:
    原始代码使用 (0.5,), (0.5,) 作为归一化参数，这是错误的。
    MNIST数据集的正确归一化参数应该是 (0.1307,) 和 (0.3081,)。

验证方法:
    1. 检查 get_transforms() 返回的 Normalize 参数
    2. 验证参数是否为MNIST标准值
"""

import sys
sys.path.insert(0, '/Users/osx/Desktop/mnist-classifier')

from torchvision import transforms
from utils.dataset import get_transforms


def test_normalization_params():
    """测试归一化参数是否为MNIST标准值"""
    transform = get_transforms()
    
    # 获取 Normalize 变换
    normalize_transform = None
    for t in transform.transforms:
        if isinstance(t, transforms.Normalize):
            normalize_transform = t
            break
    
    assert normalize_transform is not None, "未找到 Normalize 变换"
    
    # MNIST 数据集的标准归一化参数
    expected_mean = (0.1307,)
    expected_std = (0.3081,)
    
    actual_mean = normalize_transform.mean
    actual_std = normalize_transform.std
    
    print(f"期望的均值: {expected_mean}")
    print(f"实际的均值: {actual_mean}")
    print(f"期望的标准差: {expected_std}")
    print(f"实际的标准差: {actual_std}")
    
    # 验证参数
    assert actual_mean == expected_mean, f"均值错误: 期望 {expected_mean}, 实际 {actual_mean}"
    assert actual_std == expected_std, f"标准差错误: 期望 {expected_std}, 实际 {actual_std}"
    
    print("\n✓ 测试通过: 归一化参数正确！")
    print("  - 均值: (0.1307,) - MNIST数据集像素均值")
    print("  - 标准差: (0.3081,) - MNIST数据集像素标准差")


if __name__ == "__main__":
    test_normalization_params()
