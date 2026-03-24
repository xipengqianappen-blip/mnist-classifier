"""
测试文件3：验证metrics使用的average参数
检测 utils/metrics.py 中的 precision/recall/f1 是否使用正确的 average 参数
"""
import unittest
import numpy as np
from utils.metrics import compute_metrics

class TestMetricsAverageBug(unittest.TestCase):
    def test_metrics_using_macro_average(self):
        """测试指标计算是否使用 macro 平均而非 micro"""
        # 创建有明显类别差异的测试数据（类别不平衡+特定错误模式）
        y_true = [0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2]  # 类别0:6, 类别1:2, 类别2:4
        y_pred = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 1, 1]  # 特定错误模式
        
        metrics = compute_metrics(y_true, y_pred)
        
        print("当前指标值：")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1:        {metrics['f1']:.4f}")
        
        # micro平均下，precision=recall=f1=accuracy
        # macro平均下，这些值通常不相等
        accuracy = metrics['accuracy']
        
        # 如果使用micro，这四个值会非常接近
        # 我们检查precision是否不等于accuracy（说明使用的是macro）
        precision_acc_diff = abs(metrics['precision'] - accuracy)
        recall_acc_diff = abs(metrics['recall'] - accuracy)
        f1_acc_diff = abs(metrics['f1'] - accuracy)
        
        print(f"\n与Accuracy的差异：")
        print(f"  Precision差异: {precision_acc_diff:.6f}")
        print(f"  Recall差异:    {recall_acc_diff:.6f}")
        print(f"  F1差异:        {f1_acc_diff:.6f}")
        
        # 更准确的测试：比较precision和recall是否不同
        # 在micro平均下，precision和recall必定相等且等于accuracy
        # 在macro平均下，它们通常是不同的
        precision_recall_diff = abs(metrics['precision'] - metrics['recall'])
        
        print(f"  Precision与Recall差异: {precision_recall_diff:.6f}")
        
        # 关键断言：在micro平均下precision=recall=f1=accuracy
        # 所以如果三者有差异，说明是macro
        all_equal = (abs(metrics['precision'] - metrics['recall']) < 1e-6 and
                    abs(metrics['recall'] - metrics['f1']) < 1e-6 and 
                    abs(metrics['f1'] - accuracy) < 1e-6)
        
        self.assertFalse(all_equal,
                        "BUG: Precision=Recall=F1=Accuracy，说明使用了 micro 平均而非 macro！\n"
                        "这导致三个指标完全相等，失去评估意义")
        
        # 额外检查：至少有两个指标有显著差异
        significant_diff_count = sum([
            precision_acc_diff > 1e-3,
            recall_acc_diff > 1e-3,
            f1_acc_diff > 1e-3
        ])
        
        self.assertGreaterEqual(significant_diff_count, 1,
                               "BUG: 所有指标都过于接近，疑似使用了 micro 平均")
        
        print("\n✓ Precision/Recall/F1 正确使用了 macro 平均！")
        print("  (各指标值有明显差异，说明不是micro平均)")

if __name__ == "__main__":
    unittest.main()
