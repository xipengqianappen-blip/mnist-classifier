"""
MNIST 分类器单元测试

运行方式: python -m pytest tests/test_model.py -v
"""

import torch
import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.cnn_model import MNISTClassifier, count_parameters
from utils.metrics import compute_metrics


class TestMNISTClassifier:
    """CNN 模型的测试用例"""

    def setup_method(self):
        self.model = MNISTClassifier(num_classes=10)

    def test_output_shape(self):
        """测试模型输出形状是否正确"""
        batch_size = 4
        x = torch.randn(batch_size, 1, 28, 28)
        output = self.model(x)
        assert output.shape == (batch_size, 10), \
            f"期望形状 ({batch_size}, 10)，实际得到 {output.shape}"

    def test_single_sample(self):
        """测试单个样本输入"""
        x = torch.randn(1, 1, 28, 28)
        output = self.model(x)
        assert output.shape == (1, 10)

    def test_parameter_count(self):
        """测试模型参数量在合理范围内"""
        num_params = count_parameters(self.model)
        assert num_params < 1_000_000, \
            f"模型参数量过多: {num_params}"
        assert num_params > 1_000, \
            f"模型参数量过少: {num_params}"

    def test_output_no_nan(self):
        """测试输出不包含 NaN 或 Inf"""
        x = torch.randn(2, 1, 28, 28)
        output = self.model(x)
        assert not torch.isnan(output).any(), "输出包含 NaN"
        assert not torch.isinf(output).any(), "输出包含 Inf"

    def test_gradient_flow(self):
        """测试梯度能否正常反向传播"""
        x = torch.randn(2, 1, 28, 28)
        output = self.model(x)
        loss = output.sum()
        loss.backward()

        for name, param in self.model.named_parameters():
            assert param.grad is not None, f"{name} 没有梯度"
            assert not torch.isnan(param.grad).any(), f"{name} 的梯度包含 NaN"


class TestMetrics:
    """评估指标的测试用例"""

    def test_perfect_predictions(self):
        """测试完美预测时的指标"""
        y_true = [0, 1, 2, 3, 4]
        y_pred = [0, 1, 2, 3, 4]
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["accuracy"] == 1.0

    def test_all_wrong_predictions(self):
        """测试全部预测错误时的指标"""
        y_true = [0, 1, 2, 3, 4]
        y_pred = [1, 2, 3, 4, 0]
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["accuracy"] == 0.0

    def test_confusion_matrix_shape(self):
        """测试混淆矩阵的形状"""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 2, 1, 0, 0, 2]
        metrics = compute_metrics(y_true, y_pred)
        cm = metrics["confusion_matrix"]
        assert cm.shape == (3, 3)

    def test_metrics_keys(self):
        """测试返回的指标字典包含所有预期的键"""
        y_true = [0, 1, 2]
        y_pred = [0, 1, 1]
        metrics = compute_metrics(y_true, y_pred)
        expected_keys = {"accuracy", "precision", "recall", "f1", "confusion_matrix"}
        assert set(metrics.keys()) == expected_keys


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
