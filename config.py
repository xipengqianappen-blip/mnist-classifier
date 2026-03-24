"""
MNIST 分类器的超参数与配置文件
"""

import torch

# --- 数据配置 ---
DATA_DIR = "./data"
NUM_CLASSES = 10
INPUT_CHANNELS = 1
IMAGE_SIZE = 28

# --- 训练配置 ---
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 10
WEIGHT_DECAY = 1e-4

# --- 模型保存 ---
CHECKPOINT_DIR = "./checkpoints"
BEST_MODEL_PATH = "./checkpoints/best_model.pth"

# --- 设备选择 ---
def get_device():
    """自动选择最佳设备：MPS（Apple Silicon）> CUDA > CPU"""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

DEVICE = get_device()
