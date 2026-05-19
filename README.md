# 因果推理引导的KAN注意力脑肿瘤分类框架

PyTorch 复现 — 对应论文:

**樊亚文, 王翔, 岳震, 俞晓帆. 因果推理引导的KAN注意力脑肿瘤分类框架[J]. 电子与信息学报, 2026, 48(3): 1056-1066.**
DOI: 10.11999/JEIT250865

## 项目结构

```
D:\论文2\
├── config.py                 # 全局配置（超参数、路径、数据集信息）
├── train.py                  # 训练脚本
├── eval.py                   # 评估/可视化脚本
├── download_datasets.py      # 数据集下载
├── requirements.txt          # 依赖列表
├── models/
│   ├── kan_layer.py          # KAN 层（B样条基函数实现）
│   ├── kan_attention.py      # KAN注意力模块 (KAM) + SE/CBAM对比
│   ├── backbone.py           # ResNet + KAM 主干网络
│   └── clip_extractor.py     # CLIP 无监督特征提取器
├── data/
│   └── dataset.py            # 数据加载与预处理
├── utils/
│   ├── cbi.py                # CBI指标计算 + 因果干预采样
│   └── loss.py               # 因果增强损失函数 CELoss
├── checkpoints/              # 模型保存目录
└── logs/                     # TensorBoard 日志
```

## 环境配置

```bash
pip install -r requirements.txt
```

核心依赖: PyTorch, torchvision, CLIP (openai), scikit-learn, numpy, tqdm

## 数据集准备

### 方式一：自动下载

```bash
# 下载所有公开数据集
python download_datasets.py --auto

# 仅下载 DS1 (Kaggle)
python download_datasets.py --ds1

# 仅下载 DS2 (Figshare)
python download_datasets.py --ds2
```

### 方式二：手动下载

- **DS1**: 从 [Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) 下载，解压到 `datasets/DS1/`
- **DS2**: 从 [Figshare](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) 下载，解压到 `datasets/DS2/`

数据集目录结构要求:
```
datasets/
├── DS1/
│   ├── train/  (或 Training/)
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── pituitary/
│   │   └── notumor/
│   └── test/   (或 Testing/)
│       └── ...
├── DS2/
│   ├── train/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   └── pituitary/
│   └── test/
│       └── ...
└── private/    # 私人数据集（需自行获取）
```

## 使用方法

### 完整训练（含因果推理）

```bash
# DS1 数据集
python train.py --dataset DS1 --attention kan --alpha 0.5

# DS2 数据集
python train.py --dataset DS2 --attention kan --alpha 0.5

# 禁用因果推理（对比实验）
python train.py --dataset DS1 --no_causal --attention kan

# 使用不同注意力模块（论文表4对比）
python train.py --dataset DS1 --attention se    # SE 注意力
python train.py --dataset DS1 --attention cbam  # CBAM 注意力
python train.py --dataset DS1 --attention none  # 无注意力（基线）
```

### 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--dataset` | 数据集 (DS1/DS2/private) | DS1 |
| `--backbone` | 主干网络 | resnet18 |
| `--attention` | 注意力类型 (kan/se/cbam/none) | kan |
| `--epochs` | 训练轮数 | 100 |
| `--batch_size` | 批次大小 | 32 |
| `--lr` | 初始学习率 | 0.01 |
| `--alpha` | 因果损失权重 | 0.5 |
| `--cbi_threshold` | CBI阈值 τ | 0.65 |
| `--num_clusters` | 聚类数 k | 5 |
| `--no_causal` | 禁用因果推理 | False |
| `--resume` | 恢复训练的checkpoint | None |
| `--seed` | 随机种子 | 42 |

### 评估模型

```bash
python eval.py --checkpoint checkpoints/DS1_best.pth --data_dir datasets/DS1
python eval.py --checkpoint checkpoints/DS1_best.pth --data_dir datasets/DS1 --visualize
```

## 论文复现结果

| 数据集 | 准确率 | 精确率 | 敏感性 | 特异性 |
|--------|--------|--------|--------|--------|
| DS1   | 99.92% | 99.92% | 99.92% | 99.98% |
| DS2   | 98.86% | 98.80% | 98.70% | 99.40% |
| Private | 90.91% | 90.86% | 90.88% | 95.45% |

## 核心模块说明

### KAN 层 (`models/kan_layer.py`)
- 使用 Cox-de Boor 递归公式实现 B 样条基函数
- 每个输入-输出对之间有独立的样条函数
- 支持可选的残差连接（线性偏置路径）

### KAN 注意力模块 (`models/kan_attention.py`)
- 将 SE 模块中的全连接层替换为 KAN 层
- 保留 GAP → 降维 → ReLU → 升维 → Sigmoid 结构
- 参数增量极小（表4: 11.178M→11.188M）

### CBI 指标 (`utils/cbi.py`)
- 基于信息熵衡量簇内标签分布均衡度
- CBI(g) = -1/log(K) * Σ p*log₂(p)
- 阈值 τ=0.65 区分因果因子与混淆因子

### 因果干预 (`utils/cbi.py`)
- 基于 SCM 后门准则
- 每个批次 8:2 混合原始样本与混淆样本
- 阻断后门路径 C→F→Y

### 损失函数 (`utils/loss.py`)
- L_total = L_CE + α * L_causal
- α 推荐区间 0.3~0.7

## 参考资料

1. Liu et al. "KAN: Kolmogorov-Arnold Networks." ICLR 2024.
2. Radford et al. "Learning Transferable Visual Models from Natural Language Supervision." ICML 2021.
3. Cheng, Jun. "Brain Tumor Dataset." Figshare (2017). DOI: 10.6084/m9.figshare.1512427.
