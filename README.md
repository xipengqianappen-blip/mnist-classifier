# MNIST 手写数字识别器

基于 PyTorch 的轻量级手写数字（0-9）图像分类项目，使用经典 MNIST 数据集进行训练。专为 Apple Silicon（M1/M2）优化，支持 MPS 加速。

## 项目结构

```
mnist-classifier/
├── README.md               # 项目说明
├── requirements.txt         # 依赖包
├── config.py                # 超参数与配置
├── train.py                 # 模型训练脚本
├── predict.py               # 推理 / 预测脚本
├── evaluate.py              # 模型评估（含多种指标）
├── models/
│   ├── __init__.py
│   └── cnn_model.py         # CNN 网络结构定义
├── utils/
│   ├── __init__.py
│   ├── dataset.py           # 数据加载与预处理
│   └── metrics.py           # 评估指标（准确率、精确率、召回率、F1）
├── tests/
│   ├── __init__.py
│   └── test_model.py        # 单元测试
├── checkpoints/             # 模型检查点保存目录
└── data/                    # MNIST 数据（自动下载）
```

## 功能特性

- **CNN 网络架构**：紧凑的卷积神经网络，适合 M1 Mac（8GB 内存）运行
- **MPS 加速**：自动检测并使用 Apple Silicon GPU
- **训练流程**：完整的训练循环，含损失跟踪和模型检查点保存
- **评估指标**：准确率、精确率、召回率、F1 分数、混淆矩阵
- **推理预测**：支持单张图片预测和批量演示预测

## 环境搭建

```bash
# 创建虚拟环境
python3 -m venv venv
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

## 使用方法

### 训练模型

```bash
python train.py
```

首次运行会自动下载 MNIST 数据集。训练过程中最优模型将保存至 `checkpoints/best_model.pth`。

### 评估模型

```bash
python evaluate.py
```

输出各类别的精确率、召回率、F1 分数，以及整体准确率和混淆矩阵图。

### 预测推理

```bash
# 对单张图片进行预测
python predict.py --image 图片路径.png

# 在测试集上演示预测（前10个样本）
python predict.py --demo
```

## 超参数配置

所有超参数集中在 `config.py` 中管理：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `BATCH_SIZE` | 64 | 训练批次大小 |
| `LEARNING_RATE` | 0.001 | Adam 优化器学习率 |
| `EPOCHS` | 10 | 训练轮数 |
| `NUM_CLASSES` | 10 | 类别数（数字 0-9） |

## 系统要求

- Python 3.9+
- PyTorch 2.0+（Apple Silicon 需支持 MPS）
- torchvision
- scikit-learn
- numpy
- Pillow

## 许可证

MIT
