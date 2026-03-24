"""
测试文件4: 验证 predict.py 的归一化参数与训练一致

Bug说明:
    原始代码 predict_image() 中使用了 (0.5,), (0.5,) 的归一化参数，
    而训练时使用的是 MNIST 标准参数 (0.1307,), (0.3081,)。
    这会导致训练和推理的数据预处理不一致，预测结果不准确。

验证方法:
    1. 检查 predict_image() 使用的变换是否与 get_transforms() 一致
    2. 验证归一化参数是否为 MNIST 标准值
"""

import sys
sys.path.insert(0, '/Users/osx/Desktop/mnist-classifier')

import torch
from torchvision import transforms
from predict import predict_image
from utils.dataset import get_transforms


def test_predict_uses_correct_normalization():
    """测试 predict.py 使用正确的归一化参数"""
    
    # 获取训练时使用的变换
    train_transform = get_transforms()
    
    # 提取训练时的 Normalize 参数
    train_normalize = None
    for t in train_transform.transforms:
        if isinstance(t, transforms.Normalize):
            train_normalize = t
            break
    
    assert train_normalize is not None, "训练变换中未找到 Normalize"
    
    print("训练使用的归一化参数:")
    print(f"  均值: {train_normalize.mean}")
    print(f"  标准差: {train_normalize.std}")
    print()
    
    # MNIST 标准参数
    expected_mean = (0.1307,)
    expected_std = (0.3081,)
    
    # 验证训练参数正确
    assert train_normalize.mean == expected_mean, f"训练均值错误"
    assert train_normalize.std == expected_std, f"训练标准差错误"
    
    # 检查 predict.py 中的变换是否使用了 get_transforms()
    # 通过检查代码导入和调用关系来验证
    import predict as predict_module
    import inspect
    
    # 获取 predict_image 函数的源代码
    source = inspect.getsource(predict_module.predict_image)
    
    # 验证是否使用了 get_transforms
    assert "get_transforms" in source, "predict_image() 应该使用 get_transforms() 来保持一致性"
    
    print("predict.py 验证:")
    print("  - predict_image() 使用了 get_transforms()")
    print("  - 确保推理时的归一化与训练时一致")
    print()
    
    print("\n✓ 测试通过: predict.py 的归一化参数与训练一致！")
    print(f"  - 均值: {expected_mean}")
    print(f"  - 标准差: {expected_std}")
    print("  - 训练和推理使用相同的预处理")


if __name__ == "__main__":
    test_predict_uses_correct_normalization()
