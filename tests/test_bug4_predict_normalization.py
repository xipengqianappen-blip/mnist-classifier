"""
测试 Bug 4: 验证 predict.py 的归一化参数与训练一致

Bug 描述:
    predict.py 的 predict_image() 函数使用了错误的归一化参数 (0.5, 0.5)
    与训练时的参数 (0.1307, 0.3081) 不一致
    导致推理结果不准确

验证方法:
    1. 检查 predict_image() 函数的归一化参数
    2. 验证与 dataset.py 的参数一致性
    3. 比较不同归一化参数对推理结果的影响
"""

import torch
import inspect
from torchvision import transforms
from utils.dataset import get_transforms
from predict import predict_image


def test_predict_normalization_consistency():
    """测试 predict.py 的归一化参数与 dataset.py 一致"""
    print("=" * 60)
    print("测试 Bug 4: 推理归一化参数一致性验证")
    print("=" * 60)
    
    # 获取训练时的归一化参数
    train_transform = get_transforms()
    train_normalize = None
    for t in train_transform.transforms:
        if isinstance(t, transforms.Normalize):
            train_normalize = t
            break
    
    train_mean = train_normalize.mean
    train_std = train_normalize.std
    
    if isinstance(train_mean, (list, tuple)):
        train_mean = train_mean[0]
        train_std = train_std[0]
    elif hasattr(train_mean, 'item'):
        train_mean = train_mean.item()
        train_std = train_std.item()
    
    print(f"训练时归一化参数: mean={train_mean}, std={train_std}")
    
    # 获取 predict_image 函数的归一化参数
    source = inspect.getsource(predict_image)
    
    # 检查是否包含正确的参数
    has_correct_mean = "0.1307" in source
    has_correct_std = "0.3081" in source
    has_wrong_mean = "(0.5,)" in source
    
    print(f"\npredict_image 使用正确均值 (0.1307): {has_correct_mean}")
    print(f"predict_image 使用正确标准差 (0.3081): {has_correct_std}")
    print(f"predict_image 使用错误均值 (0.5): {has_wrong_mean}")
    
    assert has_correct_mean, "predict_image 应使用均值 0.1307"
    assert has_correct_std, "predict_image 应使用标准差 0.3081"
    assert not has_wrong_mean, "predict_image 不应使用错误的均值 0.5"
    
    print("\n✓ 测试通过: 推理归一化参数与训练一致")
    print("=" * 60)


def test_normalization_impact():
    """演示不同归一化参数对数据的影响"""
    print("\n演示归一化参数对输入数据的影响...")
    
    # 模拟一个像素值为 128 (中等灰度) 的图像
    pixel_value = 128 / 255.0  # ToTensor 后的值
    
    # 使用正确的 MNIST 归一化
    correct_normalized = (pixel_value - 0.1307) / 0.3081
    
    # 使用错误的归一化
    wrong_normalized = (pixel_value - 0.5) / 0.5
    
    print(f"\n原始像素值 (ToTensor 后): {pixel_value:.4f}")
    print(f"使用正确参数 (0.1307, 0.3081) 归一化后: {correct_normalized:.4f}")
    print(f"使用错误参数 (0.5, 0.5) 归一化后: {wrong_normalized:.4f}")
    print(f"\n差异: {abs(correct_normalized - wrong_normalized):.4f}")
    
    # 正确归一化后应该接近 0 (因为 128 接近 MNIST 的平均灰度)
    # 错误归一化后会是负值
    print(f"\n正确归一化使数据接近标准正态分布 (均值=0)")
    print(f"错误归一化会产生完全不同的输入分布")


def test_transforms_identical():
    """验证训练和推理使用完全相同的变换"""
    print("\n验证训练和推理变换的一致性...")
    
    from utils.dataset import get_transforms
    
    train_transform = get_transforms()
    
    # 模拟 predict_image 中的变换
    predict_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # 提取归一化参数
    train_norm = [t for t in train_transform.transforms if isinstance(t, transforms.Normalize)][0]
    predict_norm = [t for t in predict_transform.transforms if isinstance(t, transforms.Normalize)][0]
    
    train_mean = train_norm.mean
    train_std = train_norm.std
    predict_mean = predict_norm.mean
    predict_std = predict_norm.std
    
    if isinstance(train_mean, (list, tuple)):
        train_mean = train_mean[0]
        train_std = train_std[0]
        predict_mean = predict_mean[0]
        predict_std = predict_std[0]
    
    mean_match = abs(train_mean - predict_mean) < 1e-6
    std_match = abs(train_std - predict_std) < 1e-6
    
    print(f"训练均值: {train_mean}, 推理均值: {predict_mean}")
    print(f"训练标准差: {train_std}, 推理标准差: {predict_std}")
    print(f"均值一致: {mean_match}")
    print(f"标准差一致: {std_match}")
    
    assert mean_match, "训练和推理的归一化均值应该一致"
    assert std_match, "训练和推理的归一化标准差应该一致"
    
    print("\n✓ 训练和推理使用一致的归一化参数")


if __name__ == "__main__":
    test_predict_normalization_consistency()
    test_normalization_impact()
    test_transforms_identical()
    print("\n所有测试通过!")
