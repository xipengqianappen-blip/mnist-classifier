"""
测试文件2: 验证 train.py 的 validate() 函数是否正确调用 model.eval()

Bug说明:
    原始代码的 validate() 函数缺少 model.eval() 调用。
    这会导致验证时 Dropout 和 BatchNorm 仍处于训练模式，
    使验证结果无法正确反映模型的真实性能。

验证方法:
    1. 创建一个包含 Dropout 和 BatchNorm 的测试模型
    2. 调用 validate() 函数
    3. 验证模型是否处于 eval 模式
"""

import sys
sys.path.insert(0, '/Users/osx/Desktop/mnist-classifier')

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 导入被测试的函数
import train


class TestModel(nn.Module):
    """包含 Dropout 和 BatchNorm 的测试模型"""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 20)
        self.bn = nn.BatchNorm1d(20)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(20, 2)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.bn(x)
        x = self.dropout(x)
        return self.fc2(x)


def test_validate_sets_eval_mode():
    """测试 validate() 是否将模型设置为 eval 模式"""
    
    # 创建测试模型
    model = TestModel()
    model.train()  # 先设置为训练模式
    
    # 验证初始状态为训练模式
    assert model.training == True, "模型初始状态应为训练模式"
    assert model.dropout.training == True, "Dropout 初始应为训练模式"
    assert model.bn.training == True, "BatchNorm 初始应为训练模式"
    
    # 创建测试数据
    dummy_data = torch.randn(16, 10)
    dummy_labels = torch.randint(0, 2, (16,))
    dataset = TensorDataset(dummy_data, dummy_labels)
    test_loader = DataLoader(dataset, batch_size=8)
    
    # 创建损失函数
    criterion = nn.CrossEntropyLoss()
    
    # 调用 validate 函数
    device = torch.device("cpu")
    train.validate(model, test_loader, criterion, device)
    
    # 验证 validate() 调用后模型处于 eval 模式
    assert model.training == False, "validate() 应该将模型设置为 eval 模式"
    assert model.dropout.training == False, "validate() 后 Dropout 应该处于 eval 模式"
    assert model.bn.training == False, "validate() 后 BatchNorm 应该处于 eval 模式"
    
    print("\n✓ 测试通过: validate() 正确设置了 model.eval()！")
    print("  - 模型已切换到 eval 模式")
    print("  - Dropout 层已禁用")
    print("  - BatchNorm 层使用训练时的统计量")


if __name__ == "__main__":
    test_validate_sets_eval_mode()
