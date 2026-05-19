"""
评估脚本 — 生成论文中的实验报告

功能:
1. 在测试集上评估模型性能（准确率、精确率、敏感性、特异性）
2. 生成混淆矩阵（论文图4）
3. Grad-CAM++ 热力图可视化（论文图5）
4. t-SNE 特征可视化（论文图6）
5. 对比实验表格输出（论文表2）
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")  # 无GUI后端
import matplotlib.pyplot as plt
import seaborn as sns

# 添加项目根目录
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CKPT_DIR
from data.dataset import get_transform
from models.backbone import create_model


# ============ 混淆矩阵可视化 (论文图4) ============
def plot_confusion_matrix(all_preds, all_labels, class_names, save_path):
    """
    绘制混淆矩阵（对应论文图4）

    论文图4分别展示了在DS1、DS2和私人数据集上的混淆矩阵结果
    """
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(all_labels, all_preds)
    cm_normalized = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)

    plt.title("Confusion Matrix (论文图4)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[保存] 混淆矩阵: {save_path}")


# ============ Grad-CAM++ 可视化 (论文图5) ============
class GradCAMPlusPlus:
    """
    Grad-CAM++ 实现（对应论文3.9节，图5）

    论文使用 Grad-CAM++ 进行热力图可视化，比较本文方法与 GoogleNet、
    LeViT、TinyViT 的注意力区域差异
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, x, class_idx=None):
        """生成Grad-CAM++热力图"""
        # 前向
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        # 反向传播
        self.model.zero_grad()
        one_hot = torch.zeros_like(logits)
        one_hot[0, class_idx] = 1
        logits.backward(gradient=one_hot, retain_graph=True)

        # Grad-CAM++ 权重计算
        gradients = self.gradients  # (1, C, H, W)
        activations = self.activations  # (1, C, H', W')

        alpha_num = gradients ** 2
        alpha_denom = 2 * gradients ** 2
        alpha_denom += torch.sum(activations * gradients ** 2, dim=(2, 3), keepdim=True)
        alpha_denom += 1e-7
        alpha = alpha_num / alpha_denom

        weights = torch.sum(gradients * torch.nn.functional.relu(activations), dim=(2, 3))
        cam = torch.sum(weights.view(*weights.shape, 1, 1) * activations, dim=1, keepdim=True)
        cam = torch.nn.functional.relu(cam)

        # 归一化
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-7)

        return cam


def plot_gradcam_samples(model, test_loader, class_names, device, save_dir, num_samples=8):
    """
    Grad-CAM++ 可视化（对应论文图5）

    论文指出: "本文方法能够稳定关注于转移瘤的核心区域，有效抑制背景干扰"
    """
    # 定位最后一个卷积层作为目标层
    target_layer = model.backbone.layer4

    gradcam = GradCAMPlusPlus(model, target_layer)

    # 收集样本
    samples = []
    for images, labels in test_loader:
        for i in range(len(images)):
            samples.append((images[i], labels[i]))
            if len(samples) >= num_samples:
                break
        if len(samples) >= num_samples:
            break

    fig, axes = plt.subplots(2, num_samples, figsize=(4 * num_samples, 8))

    for i, (img_tensor, label) in enumerate(samples):
        # 原始图像（反归一化）
        img = img_tensor.cpu().numpy().transpose(1, 2, 0)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = np.clip(img * std + mean, 0, 1)

        # Grad-CAM
        input_tensor = img_tensor.unsqueeze(0).to(device)
        cam = gradcam.generate(input_tensor)
        from skimage.transform import resize
        cam_resized = resize(cam, (img.shape[0], img.shape[1]), preserve_range=True)

        # 标注
        pred = model(input_tensor).argmax(dim=1).item()

        axes[0, i].imshow(img)
        axes[0, i].set_title(f"True: {class_names[label]}\nPred: {class_names[pred]}")
        axes[0, i].axis("off")

        axes[1, i].imshow(img)
        axes[1, i].imshow(cam_resized, cmap="jet", alpha=0.5)
        axes[1, i].set_title("Grad-CAM++")
        axes[1, i].axis("off")

    plt.tight_layout()
    save_path = os.path.join(save_dir, "gradcam_visualization.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[保存] Grad-CAM++ 可视化: {save_path}")


# ============ t-SNE 可视化 (论文图6) ============
def plot_tsne(model, test_loader, device, save_path):
    """
    t-SNE 特征可视化（对应论文图6）

    论文3.10节: 验证因果推理引导模块的有效性
    "不同聚类簇中伪标签与真实标签的一致性存在明显差异"
    """
    from sklearn.manifold import TSNE

    model.eval()
    features = []
    labels_list = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            # 获取池化前的特征
            x = model.backbone.conv1(images)
            x = model.backbone.bn1(x)
            x = model.backbone.relu(x)
            x = model.backbone.maxpool(x)
            x = model.backbone.layer1(x)
            x = model.backbone.layer2(x)
            x = model.backbone.layer3(x)
            x = model.backbone.layer4(x)
            x = model.backbone.avgpool(x)
            feat = torch.flatten(x, 1).cpu().numpy()
            features.append(feat)
            labels_list.append(labels.numpy())

    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels_list, axis=0)

    # t-SNE 降维
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    features_2d = tsne.fit_transform(features)

    # 绘制
    plt.figure(figsize=(10, 8))
    unique_labels = np.unique(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

    for i, label in enumerate(unique_labels):
        mask = labels == label
        plt.scatter(features_2d[mask, 0], features_2d[mask, 1],
                    c=[colors[i]], label=f"Class {label}",
                    alpha=0.7, s=30)

    plt.title("t-SNE Feature Visualization (论文图6)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[保存] t-SNE 可视化: {save_path}")


# ============ 模型参数量 & FLOPs 统计 (论文表4) ============
def compute_model_stats(model, input_size=(3, 224, 224)):
    """
    计算模型的参数量和 FLOPs

    论文表4比较了不同注意力模块的参数量和Flops:
    - ResNet18: 11.178M params, 1.8186G FLOPs
    - ResNet18+KAM: 11.188M params, 1.8189G FLOPs
    """
    total_params = sum(p.numel() for p in model.parameters())

    try:
        from thop import profile
        input_tensor = torch.randn(1, *input_size)
        flops, _ = profile(model, inputs=(input_tensor,), verbose=False)
        print(f"  参数量: {total_params/1e6:.3f}M")
        print(f"  FLOPs: {flops/1e9:.4f}G")
        return total_params, flops
    except ImportError:
        print(f"  参数量: {total_params/1e6:.3f}M")
        print(f"  FLOPs: 请安装 thop (pip install thop) 后查看")
        return total_params, None


def main():
    """主评估函数"""
    parser = argparse.ArgumentParser(description="脑肿瘤分类模型评估")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="模型checkpoint路径")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="测试集目录")
    parser.add_argument("--save_dir", type=str, default="results",
                        help="结果保存目录")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--visualize", action="store_true",
                        help="生成可视化结果")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 加载 checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint.get("config", {})
    num_classes = config.get("num_classes", 4)
    class_names = config.get("class_names", ["class_" + str(i) for i in range(num_classes)])

    print(f"[加载] checkpoint: {args.checkpoint}")
    print(f"[配置] 类别: {num_classes}, 名称: {class_names}")

    # 创建模型
    model = create_model(
        num_classes=num_classes,
        backbone_name=config.get("backbone", "resnet18"),
        attention_type=config.get("attention", "kan"),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    # 模型统计
    print("\n[模型统计]")
    compute_model_stats(model)

    # 数据加载
    transform = get_transform(is_train=False)
    from data.dataset import BrainTumorDataset
    test_dataset = BrainTumorDataset(
        Path(args.data_dir), transform=transform, is_train=True
        if "train" in args.data_dir else False
    )

    # 如果是train目录，尝试找test目录
    test_path = Path(args.data_dir)
    if (test_path / "test").exists():
        test_dataset = BrainTumorDataset(
            test_path / "test", transform=transform, is_train=False
        )

    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4
    )

    # 评估
    from train import evaluate
    print("\n[评估]")
    metrics = evaluate(model, test_loader, device)

    print(f"\n========== 评估结果 ==========")
    print(f"  准确率 (Acc):         {metrics['accuracy']:.2f}%")
    print(f"  精确率 (Precision):   {metrics['precision']:.2f}%")
    print(f"  敏感性 (Sensitivity): {metrics['sensitivity']:.2f}%")
    print(f"  特异性 (Specificity): {metrics['specificity']:.2f}%")
    print(f"==============================\n")

    # 各类别指标
    print("[各类别指标]")
    for c, m in metrics.get("per_class", {}).items():
        print(f"  类别 {c}: Precision={m['precision']:.4f}, "
              f"Sensitivity={m['sensitivity']:.4f}, "
              f"Specificity={m['specificity']:.4f}, "
              f"F1={m['f1']:.4f}")

    # 可视化
    if args.visualize and len(test_dataset) > 0:
        print("\n[可视化] 生成混淆矩阵...")
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                logits = model(images)
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.numpy())

        plot_confusion_matrix(
            np.array(all_preds), np.array(all_labels),
            class_names, save_dir / "confusion_matrix.png"
        )

        # t-SNE
        print("[可视化] 生成 t-SNE...")
        plot_tsne(model, test_loader, device, save_dir / "tsne_features.png")

        print(f"\n所有结果已保存至: {save_dir}")


if __name__ == "__main__":
    main()
