"""
MNIST 分类器推理脚本

用法:
    python predict.py --image 图片路径.png
    python predict.py --demo
"""

import argparse
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

import config
from models.cnn_model import MNISTClassifier
from utils.dataset import get_test_loader


def load_model():
    """从检查点加载训练好的模型"""
    model = MNISTClassifier(num_classes=config.NUM_CLASSES).to(config.DEVICE)
    checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=config.DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def predict_image(model, image_path):
    """
    对单张图片进行数字预测。

    参数:
        model: 训练好的模型
        image_path: 图片文件路径

    返回:
        (预测类别, 置信度, 所有类别概率) 的元组
    """
    # 加载并预处理图片
    # 使用与训练时一致的归一化参数
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    image = Image.open(image_path)
    image_tensor = transform(image).unsqueeze(0).to(config.DEVICE)

    # 预测
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted = probabilities.max(1)

    return predicted.item(), confidence.item(), probabilities.squeeze().cpu().numpy()


def demo_predict(model, num_samples=10):
    """
    在测试集样本上演示预测效果。

    参数:
        model: 训练好的模型
        num_samples: 演示的样本数量
    """
    test_loader = get_test_loader(batch_size=num_samples)
    images, labels = next(iter(test_loader))
    images = images.to(config.DEVICE)

    with torch.no_grad():
        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)
        confidences, predictions = probabilities.max(1)

    print(f"\n{'样本':<8} {'真实值':<8} {'预测值':<8} {'置信度':<12} {'结果'}")
    print("-" * 50)

    correct = 0
    for i in range(num_samples):
        is_correct = predictions[i].item() == labels[i].item()
        correct += is_correct
        status = "✓ 正确" if is_correct else "✗ 错误"
        print(f"  {i+1:<6} {labels[i].item():<8} {predictions[i].item():<8} "
              f"{confidences[i].item():.4f}       {status}")

    print(f"\n准确率: {correct}/{num_samples} ({100*correct/num_samples:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="MNIST 手写数字预测")
    parser.add_argument("--image", type=str, help="待预测的数字图片路径")
    parser.add_argument("--demo", action="store_true", help="在测试集上演示预测")
    args = parser.parse_args()

    model = load_model()

    if args.image:
        pred, conf, probs = predict_image(model, args.image)
        print(f"\n预测数字: {pred}")
        print(f"置信度: {conf:.4f}")
        print(f"\n各类别概率分布:")
        for i, p in enumerate(probs):
            bar = "█" * int(p * 30)
            print(f"  {i}: {p:.4f} {bar}")

    elif args.demo:
        demo_predict(model)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
