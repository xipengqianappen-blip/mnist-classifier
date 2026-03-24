"""
MNIST 分类器评估脚本

用法:
    python evaluate.py
"""

import torch
import config
from models.cnn_model import MNISTClassifier
from utils.dataset import get_test_loader
from utils.metrics import compute_metrics, print_classification_report, plot_confusion_matrix


def evaluate():
    """加载最优模型并在测试集上进行完整评估"""
    print("正在加载模型:", config.BEST_MODEL_PATH)

    # 加载模型
    model = MNISTClassifier(num_classes=config.NUM_CLASSES).to(config.DEVICE)
    checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=config.DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"已加载第 {checkpoint['epoch']+1} 轮的模型 "
          f"(验证准确率: {checkpoint['val_acc']:.2f}%)")
    print()

    # 加载测试数据
    test_loader = get_test_loader()

    # 收集所有预测结果
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(config.DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    # 打印分类报告
    class_names = [f"数字 {i}" for i in range(10)]
    print_classification_report(all_labels, all_preds, class_names)

    # 保存混淆矩阵
    plot_confusion_matrix(all_labels, all_preds, save_path="confusion_matrix.png")


if __name__ == "__main__":
    evaluate()
