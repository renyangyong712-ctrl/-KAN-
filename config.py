"""
配置文件 - 因果推理引导的KAN注意力脑肿瘤分类框架
论文: 电子与信息学报, 2026, Vol.48 No.3
"""

import os
from pathlib import Path

# ==================== 路径配置 ====================
# 项目根目录
BASE_DIR = Path(__file__).resolve().parent

# 数据集根目录（请根据实际情况修改）
DATA_DIR = BASE_DIR / "datasets"

# DS1 数据集（Kaggle Brain Tumor MRI Dataset）
DS1_DIR = DATA_DIR / "DS1"
# DS2 数据集（Cheng公开发布）
DS2_DIR = DATA_DIR / "DS2"
# 私人数据集（需自行准备）
PRIVATE_DIR = DATA_DIR / "private"

# 模型保存路径
CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"

# 确保目录存在
for d in [CKPT_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

# ==================== 模型配置 ====================
# 主干网络
BACKBONE = "resnet18"          # 论文使用 ResNet18 进行消融实验
PRETRAINED = True              # 是否使用 ImageNet 预训练权重

# KAN 注意力模块参数
KAN_CONFIG = {
    "hidden_dim": None,         # 默认与输入通道数相同
    "spline_order": 3,          # B样条阶数（论文默认3阶）
    "num_splines": 8,           # 每个输入维度的样条基函数数量 M
    "grid_min": -1.0,           # 网格范围下限
    "grid_max": 1.0,            # 网格范围上限
    "add_bias": True,           # 是否添加偏置项（类似残差连接）
}

# CLIP 特征提取配置
CLIP_CONFIG = {
    "model_name": "ViT-B/32",   # CLIP 视觉编码器型号
    "device": "cuda",           # 运行设备
    "feature_layer": -2,        # 取倒数第2层特征
}

# ==================== 因果推理配置 ====================
CAUSAL_CONFIG = {
    "cbi_threshold": 0.65,      # CBI 阈值 τ（论文取0.65）
    "confound_ratio": 0.2,      # 每批次混淆样本比例（论文8:2，即20%）
    "alpha": 0.5,               # 因果增强损失权重 α（论文推荐0.3~0.7）
    "num_clusters": 5,          # K-Means 聚类数 k
}

# ==================== 训练配置 ====================
TRAIN_CONFIG = {
    "epochs": 100,              # 论文训练100个epoch
    "batch_size": 32,           # 论文batch size为32
    "lr": 0.01,                 # 初始学习率
    "momentum": 0.9,            # SGD动量
    "weight_decay": 0.01,       # 权重衰减
    "num_workers": 4,           # 数据加载进程数
    "device": "cuda",           # 训练设备
    "train_ratio": 0.8,         # 训练集划分比例
    "seed": 42,                 # 随机种子
    "pin_memory": True,         # 是否使用pin memory加速
}

# ==================== 数据集信息（论文表1） ====================
DATASET_INFO = {
    "DS1": {
        "classes": ["glioma", "meningioma", "pituitary", "no_tumor"],
        "num_classes": 4,
        "total": 7023,
        "train": 5712,
        "test": 1311,
    },
    "DS2": {
        "classes": ["glioma", "meningioma", "pituitary"],
        "num_classes": 3,
        "total": 3064,
        "train": 2451,
        "test": 613,
    },
    "private": {
        "classes": ["glioma", "DLBCL", "metastatic"],
        "num_classes": 3,
        "total": 2102,
        "train": 1680,
        "test": 422,
    },
}
