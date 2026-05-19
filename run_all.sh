#!/bin/bash
# 完整实验运行脚本
# 复现论文表2、表3、表4中的实验

echo "========================================"
echo "因果推理引导的KAN注意力脑肿瘤分类框架"
echo "完整实验脚本"
echo "========================================"

# ============ 环境准备 ============
echo "[1/5] 安装依赖..."
pip install -r requirements.txt -q

# ============ 数据集下载 ============
echo "[2/5] 下载数据集..."
python download_datasets.py --auto

# ============ DS1 实验 ============
echo "[3/5] DS1 数据集实验..."

# 基线模型
python train.py --dataset DS1 --attention none --no_causal --epochs 100 --seed 42

# 消融实验（论文表3）
python train.py --dataset DS1 --attention none --alpha 0.5 --epochs 100  # +Causal
python train.py --dataset DS1 --attention kan --no_causal --epochs 100     # +KAM
python train.py --dataset DS1 --attention kan --alpha 0.5 --epochs 100     # +Causal+KAM

# 注意力对比（论文表4）
python train.py --dataset DS1 --attention se --no_causal --epochs 100
python train.py --dataset DS1 --attention cbam --no_causal --epochs 100

# ============ DS2 实验 ============
echo "[4/5] DS2 数据集实验..."

python train.py --dataset DS2 --attention none --no_causal --epochs 100
python train.py --dataset DS2 --attention kan --alpha 0.5 --epochs 100

# 因果权重 α 敏感性分析（论文表5）
for alpha in 0.0 0.1 0.3 0.5 0.7 0.9; do
    python train.py --dataset DS2 --attention kan --alpha $alpha --epochs 100
done

# ============ 私人数据集实验 ============
echo "[5/5] 私人数据集实验（如已准备）..."
if [ -d "datasets/private/train" ]; then
    python train.py --dataset private --attention none --no_causal --epochs 100
    python train.py --dataset private --attention kan --alpha 0.5 --epochs 100
fi

echo "========================================"
echo "所有实验完成！"
echo "========================================"
