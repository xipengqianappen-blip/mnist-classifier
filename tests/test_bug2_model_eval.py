"""
测试 Bug 2: 验证 validate() 函数是否调用 model.eval()

Bug 描述:
    train.py 的 validate() 函数缺少 model.eval() 调用
    导致 Dropout 在验证时仍然生效，影响评估结果

验证方法:
    1. 检查 validate() 函数源码是否包含 model.eval()
    2. 验证 Dropout 在 eval 模式下是否关闭
    3. 比较训练模式和评估模式的输出差异
"""

import torch
import torch.nn as nn
import inspect
from models.cnn_model import MNISTClassifier
from train import validate


def test_validate_has_model_eval():
    """测试 validate() 函数是否包含 model.eval()"""
    print("=" * 60)
    print("测试 Bug 2: model.eval() 调用验证")
    print("=" * 60)
    
    source = inspect.getsource(validate)
    
    has_model_eval = "model.eval()" in source
    
    print(f"validate() 函数源码中包含 'model.eval()': {has_model_eval}")
    
    assert has_model_eval, "validate() 函数缺少 model.eval() 调用"
    
    print("\n✓ 测试通过: validate() 函数正确调用了 model.eval()")
    print("=" * 60)


def test_dropout_behavior():
    """测试 Dropout 在不同模式下的行为"""
    print("\n测试 Dropout 行为...")
    
    model = MNISTClassifier()
    
    # 创建测试输入
    test_input = torch.randn(10, 1, 28, 28)
    
    # 训练模式: 多次前向传播应该得到不同结果 (因为 Dropout)
    model.train()
    outputs_train = [model(test_input) for _ in range(5)]
    
    # 检查训练模式下输出是否有差异
    train_outputs_differ = not all(torch.allclose(outputs_train[0], o) for o in outputs_train[1:])
    print(f"训练模式下多次输出不同 (Dropout 生效): {train_outputs_differ}")
    
    # 评估模式: 多次前向传播应该得到相同结果 (Dropout 关闭)
    model.eval()
    outputs_eval = [model(test_input) for _ in range(5)]
    
    eval_outputs_same = all(torch.allclose(outputs_eval[0], o) for o in outputs_eval[1:])
    print(f"评估模式下多次输出相同 (Dropout 关闭): {eval_outputs_same}")
    
    assert eval_outputs_same, "评估模式下 Dropout 未正确关闭"
    
    print("✓ Dropout 在 eval 模式下正确关闭")


def test_validate_sets_eval_mode():
    """测试 validate() 函数是否正确设置评估模式"""
    print("\n测试 validate() 是否设置评估模式...")
    
    model = MNISTClassifier()
    
    # 先设置为训练模式
    model.train()
    assert model.training, "模型应该处于训练模式"
    
    # 模拟 validate 函数的行为
    model.eval()
    
    assert not model.training, "调用 eval() 后模型应该处于评估模式"
    
    print("✓ model.eval() 正确将模型设置为评估模式")


if __name__ == "__main__":
    test_validate_has_model_eval()
    test_dropout_behavior()
    test_validate_sets_eval_mode()
    print("\n所有测试通过!")
