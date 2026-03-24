"""
测试文件3: 验证 utils/metrics.py 的 precision/recall/f1 使用 macro 平均

Bug说明:
    原始代码使用 average="micro" 计算指标，这会全局计算而不考虑类别不平衡。
    对于多分类任务应该使用 average="macro" 来公平评估每个类别的性能。

验证方法:
    1. 创建不平衡的测试数据（某些类别样本很少）
    2. 使用 compute_metrics() 计算指标
    3. 验证 macro 平均与 micro 平均的差异
    4. 确认使用的是 macro 平均
"""

import sys
sys.path.insert(0, '/Users/osx/Desktop/mnist-classifier')

import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
from utils.metrics import compute_metrics


def test_metrics_use_macro_average():
    """测试指标计算是否使用 macro 平均"""
    
    # 创建不平衡的测试数据
    # 类别0有很多样本且预测正确
    # 类别1样本很少且预测错误（模拟少数类性能差的情况）
    y_true = [0] * 90 + [1] * 10  # 90个类别0，10个类别1
    y_pred = [0] * 85 + [1] * 5 + [0] * 2 + [1] * 8  # 类别0: 85正确, 5错误; 类别1: 8正确, 2错误
    
    print("测试数据分布:")
    print(f"  类别0: 90个样本")
    print(f"  类别1: 10个样本")
    print()
    
    # 手动计算 micro 和 macro 平均
    micro_precision = precision_score(y_true, y_pred, average="micro")
    macro_precision = precision_score(y_true, y_pred, average="macro")
    
    micro_recall = recall_score(y_true, y_pred, average="micro")
    macro_recall = recall_score(y_true, y_pred, average="macro")
    
    micro_f1 = f1_score(y_true, y_pred, average="micro")
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    
    print("手动计算结果对比:")
    print(f"  Precision - Micro: {micro_precision:.4f}, Macro: {macro_precision:.4f}")
    print(f"  Recall    - Micro: {micro_recall:.4f}, Macro: {macro_recall:.4f}")
    print(f"  F1        - Micro: {micro_f1:.4f}, Macro: {macro_f1:.4f}")
    print()
    
    # 使用被测试的函数计算指标
    metrics = compute_metrics(y_true, y_pred)
    
    print("compute_metrics() 返回结果:")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")
    print()
    
    # 验证返回的是 macro 平均（应该与 macro_precision 相等，与 micro_precision 不等）
    tolerance = 1e-6
    
    # 检查 precision 是否为 macro
    assert abs(metrics['precision'] - macro_precision) < tolerance, \
        f"Precision 应该使用 macro 平均: 期望 {macro_precision:.4f}, 实际 {metrics['precision']:.4f}"
    assert abs(metrics['precision'] - micro_precision) > tolerance, \
        "Precision 不应该使用 micro 平均"
    
    # 检查 recall 是否为 macro
    assert abs(metrics['recall'] - macro_recall) < tolerance, \
        f"Recall 应该使用 macro 平均: 期望 {macro_recall:.4f}, 实际 {metrics['recall']:.4f}"
    assert abs(metrics['recall'] - micro_recall) > tolerance, \
        "Recall 不应该使用 micro 平均"
    
    # 检查 f1 是否为 macro
    assert abs(metrics['f1'] - macro_f1) < tolerance, \
        f"F1 应该使用 macro 平均: 期望 {macro_f1:.4f}, 实际 {metrics['f1']:.4f}"
    assert abs(metrics['f1'] - micro_f1) > tolerance, \
        "F1 不应该使用 micro 平均"
    
    print("\n✓ 测试通过: 指标计算使用 macro 平均！")
    print("  - macro 平均会平等对待每个类别")
    print("  - 适合评估类别不平衡的数据集")
    print("  - 与打印信息中的'宏平均'描述一致")


if __name__ == "__main__":
    test_metrics_use_macro_average()
