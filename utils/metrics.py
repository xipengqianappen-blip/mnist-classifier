"""
分类任务的评估指标工具
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def compute_metrics(y_true, y_pred):
    """
    计算分类评估指标。

    参数:
        y_true: 真实标签
        y_pred: 预测标签

    返回:
        包含准确率、精确率、召回率、F1 和混淆矩阵的字典
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="micro"),
        "recall": recall_score(y_true, y_pred, average="micro"),
        "f1": f1_score(y_true, y_pred, average="micro"),
        "confusion_matrix": confusion_matrix(y_true, y_pred)
    }

    return metrics


def print_classification_report(y_true, y_pred, class_names=None):
    """
    打印详细的分类报告。

    参数:
        y_true: 真实标签
        y_pred: 预测标签
        class_names: 类别名称列表（可选）
    """
    if class_names is None:
        class_names = [str(i) for i in range(10)]

    print("\n" + "=" * 60)
    print("分类评估报告")
    print("=" * 60)

    report = classification_report(y_true, y_pred, target_names=class_names)
    print(report)

    metrics = compute_metrics(y_true, y_pred)
    print(f"整体准确率 (Accuracy):  {metrics['accuracy']:.4f}")
    print(f"宏平均精确率 (Precision): {metrics['precision']:.4f}")
    print(f"宏平均召回率 (Recall):    {metrics['recall']:.4f}")
    print(f"宏平均 F1 分数 (F1):      {metrics['f1']:.4f}")
    print("=" * 60)


def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """
    绘制并保存混淆矩阵图。

    参数:
        y_true: 真实标签
        y_pred: 预测标签
        save_path: 图片保存路径（可选）
    """
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 8))

    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    classes = [str(i) for i in range(10)]
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=classes,
        yticklabels=classes,
        title="混淆矩阵",
        ylabel="真实标签",
        xlabel="预测标签"
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # 在格子中添加数值标注
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"混淆矩阵已保存至: {save_path}")
    else:
        plt.show()

    plt.close()
