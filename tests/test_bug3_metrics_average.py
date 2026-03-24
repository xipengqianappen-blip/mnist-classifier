"""
测试 Bug 3: 验证评估指标是否使用正确的 average 参数

Bug 描述:
    utils/metrics.py 的 precision/recall/f1 使用了 average="micro"
    对于多分类问题，micro average 会使这些指标都等于 accuracy
    失去了独立评估的意义

验证方法:
    1. 检查 compute_metrics() 函数使用的 average 参数
    2. 验证 micro 和 macro average 的区别
    3. 确认修复后指标不再完全相同
"""

import numpy as np
import inspect
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from utils.metrics import compute_metrics


def test_metrics_average_parameter():
    """测试 compute_metrics 使用的 average 参数"""
    print("=" * 60)
    print("测试 Bug 3: 评估指标 average 参数验证")
    print("=" * 60)
    
    source = inspect.getsource(compute_metrics)
    
    uses_macro = 'average="macro"' in source
    uses_micro = 'average="micro"' in source
    
    print(f"使用 average='macro': {uses_macro}")
    print(f"使用 average='micro': {uses_micro}")
    
    assert uses_macro, "应该使用 average='macro'"
    assert not uses_micro, "不应该使用 average='micro'"
    
    print("\n✓ 测试通过: 使用正确的 average='macro' 参数")
    print("=" * 60)


def test_micro_vs_macro_difference():
    """演示 micro 和 macro average 的区别"""
    print("\n演示 micro vs macro average 的区别...")
    
    # 创建一个不平衡的预测结果
    # 假设类别 0 预测完美，类别 1 预测很差
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2, 2])  # 类别 1 有 2 个错误
    
    acc = accuracy_score(y_true, y_pred)
    prec_micro = precision_score(y_true, y_pred, average='micro')
    rec_micro = recall_score(y_true, y_pred, average='micro')
    f1_micro = f1_score(y_true, y_pred, average='micro')
    
    prec_macro = precision_score(y_true, y_pred, average='macro')
    rec_macro = recall_score(y_true, y_pred, average='macro')
    f1_macro = f1_score(y_true, y_pred, average='macro')
    
    print(f"\nAccuracy: {acc:.4f}")
    print(f"\n使用 micro average:")
    print(f"  Precision: {prec_micro:.4f}")
    print(f"  Recall:    {rec_micro:.4f}")
    print(f"  F1:        {f1_micro:.4f}")
    print(f"  (注意: 三个指标都等于 accuracy!)")
    
    print(f"\n使用 macro average:")
    print(f"  Precision: {prec_macro:.4f}")
    print(f"  Recall:    {rec_macro:.4f}")
    print(f"  F1:        {f1_macro:.4f}")
    print(f"  (注意: 三个指标不同，能反映各类别表现)")
    
    # 验证 micro average 确实等于 accuracy
    assert abs(acc - prec_micro) < 1e-10, "micro precision 应该等于 accuracy"
    assert abs(acc - rec_micro) < 1e-10, "micro recall 应该等于 accuracy"
    assert abs(acc - f1_micro) < 1e-10, "micro f1 应该等于 accuracy"
    
    print("\n✓ 验证了 micro average 的冗余性")


def test_compute_metrics_returns_different_values():
    """测试修复后的 compute_metrics 返回不同的指标值"""
    print("\n测试 compute_metrics 返回有意义的独立指标...")
    
    # 创建不平衡的预测
    y_true = [0] * 100 + [1] * 100 + [2] * 100
    y_pred = [0] * 95 + [1] * 5 + [0] * 20 + [1] * 80 + [2] * 100
    
    metrics = compute_metrics(y_true, y_pred)
    
    print(f"\nAccuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1:        {metrics['f1']:.4f}")
    
    # 验证指标不完全相同
    values = [metrics['accuracy'], metrics['precision'], metrics['recall'], metrics['f1']]
    all_same = all(abs(v - values[0]) < 1e-10 for v in values[1:])
    
    assert not all_same, "修复后，precision/recall/f1 不应该都等于 accuracy"
    
    print("\n✓ 指标具有独立性，能反映模型在不同方面的表现")


if __name__ == "__main__":
    test_metrics_average_parameter()
    test_micro_vs_macro_difference()
    test_compute_metrics_returns_different_values()
    print("\n所有测试通过!")
