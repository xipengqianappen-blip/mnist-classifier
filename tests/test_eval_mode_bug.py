"""
测试文件2：验证validate函数是否调用model.eval()
检测 train.py 中的 validate() 函数是否正确设置模型为评估模式
"""
import unittest
import torch
import torch.nn as nn
from unittest.mock import MagicMock
from train import validate

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(784, 10)
        self.eval_called = False
        
    def eval(self):
        self.eval_called = True
        return super().eval()
    
    def forward(self, x):
        batch_size = x.size(0)
        x = x.view(batch_size, -1)
        return self.fc(x)

class TestEvalModeBug(unittest.TestCase):
    def test_validate_calls_model_eval(self):
        """测试validate函数是否调用了 model.eval()"""
        model = SimpleModel()
        criterion = nn.CrossEntropyLoss()
        device = torch.device("cpu")
        
        # 创建模拟的DataLoader
        mock_loader = [
            (torch.randn(2, 1, 28, 28), torch.tensor([0, 1]))
        ]
        
        # 重置标志
        model.eval_called = False
        
        # 运行validate
        with torch.no_grad():
            validate(model, mock_loader, criterion, device)
        
        # 验证model.eval()是否被调用
        self.assertTrue(model.eval_called, 
                       "BUG: validate() 函数中没有调用 model.eval()！\n"
                       "这会导致验证时dropout和batchnorm行为错误")
        
        print("✓ validate() 函数正确调用了 model.eval()！")

if __name__ == "__main__":
    unittest.main()
