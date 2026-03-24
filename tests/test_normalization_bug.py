"""
测试文件1：验证归一化参数修复
检测 utils/dataset.py 中的 Normalize 参数是否正确
"""
import unittest
from utils.dataset import get_transforms
from torchvision import transforms

class TestNormalizationBug(unittest.TestCase):
    def test_dataset_normalization_correct(self):
        """测试训练时的归一化参数是否为MNIST正确值(0.1307, 0.3081)"""
        transform = get_transforms()
        
        # 查找Normalize变换
        normalize_transform = None
        for t in transform.transforms:
            if isinstance(t, transforms.Normalize):
                normalize_transform = t
                break
        
        self.assertIsNotNone(normalize_transform, "未找到 Normalize 变换")
        
        # 验证均值和标准差
        print(f"当前 Normalize 参数:")
        print(f"  mean: {normalize_transform.mean}")
        print(f"  std:  {normalize_transform.std}")
        
        # 检查是否为正确的MNIST归一化参数
        mean_val = normalize_transform.mean[0].item() if hasattr(normalize_transform.mean[0], 'item') else normalize_transform.mean[0]
        std_val = normalize_transform.std[0].item() if hasattr(normalize_transform.std[0], 'item') else normalize_transform.std[0]
        
        self.assertAlmostEqual(mean_val, 0.1307, places=4,
                               msg="归一化均值错误，应为 0.1307")
        self.assertAlmostEqual(std_val, 0.3081, places=4,
                               msg="归一化标准差错误，应为 0.3081")
        
        # 确认不是错误的(0.5, 0.5)
        self.assertNotAlmostEqual(mean_val, 0.5, places=4,
                                  msg="归一化均值不应为 0.5")
        self.assertNotAlmostEqual(std_val, 0.5, places=4,
                                  msg="归一化标准差不应为 0.5")
        
        print("✓ 归一化参数正确！")

if __name__ == "__main__":
    unittest.main()
