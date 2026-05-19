"""
训练脚本 — 因果推理引导的KAN注意力脑肿瘤分类框架

论文复现：
- 第2.2节: 因果推理引导（CBI计算 + 因果干预采样）
- 第2.3节: KAN注意力模块
- 第2.4节: 因果增强损失
- 第3.2节: 训练配置（100 epoch, lr=0.01, momentum=0.9, weight_decay=0.01, batch=32）

用法:
    python train.py --dataset DS1 --epochs 100 --batch_size 32
    python train.py --dataset private --attention kan
"""

import os
import sys
import time
import argparse
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    BASE_DIR, DATA_DIR, CKPT_DIR, LOG_DIR,
    TRAIN_CONFIG, CAUSAL_CONFIG, KAN_CONFIG, CLIP_CONFIG,
)
from data.dataset import BrainTumorDataset, get_transform, get_dataloader
from models.backbone import create_model
from models.clip_extractor import CLIPFeatureExtractor
from utils.cbi import run_causal_pipeline
from utils.loss import CausalEnhancementLoss


def set_seed(seed):
    """设置所有随机种子以保证可重现性"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """训练一个epoch"""
    model.train()
    running_loss = 0.0
    running_ce = 0.0
    running_causal = 0.0
    correct = 0
    total = 0

    pbar = train_loader
    if hasattr(pbar, '__len__'):
        from tqdm import tqdm
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", ncols=100)

    for batch_idx, (images, labels) in enumerate(pbar):
        images, labels = images.to(device), labels.to(device)

        # 前向传播
        logits = model(images)

        # 计算损失（因果增强损失）
        # 论文2.4节: L_total = L_CE + α * L_causal
        # 此处 logits 已是混合了混淆样本的批次
        loss, loss_ce, loss_causal = criterion(logits, labels)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 统计
        running_loss += loss.item()
        running_ce += loss_ce.item()
        running_causal += loss_causal.item() if isinstance(loss_causal, torch.Tensor) else 0

        _, predicted = logits.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # 更新进度条
        if isinstance(pbar, type(tqdm([], ncols=0))):
            pbar.set_postfix({
                'loss': f"{running_loss/(batch_idx+1):.4f}",
                'acc': f"{100.*correct/total:.2f}%"
            })

    avg_loss = running_loss / len(train_loader)
    avg_ce = running_ce / len(train_loader)
    avg_causal = running_causal / len(train_loader)
    acc = 100. * correct / total

    return avg_loss, avg_ce, avg_causal, acc


@torch.no_grad()
def evaluate(model, test_loader, device):
    """在测试集上评估模型"""
    model.eval()
    correct = 0
    total = 0

    # 用于计算各类别指标的混淆矩阵
    all_preds = []
    all_labels = []

    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        _, predicted = logits.max(1)

        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    acc = 100. * correct / total

    # 计算每个类别的精确率(Precision)、敏感性(Sensitivity/Recall)、特异性(Specificity)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    num_classes = len(np.unique(all_labels))

    per_class_metrics = {}
    for c in range(num_classes):
        tp = np.sum((all_preds == c) & (all_labels == c))
        fp = np.sum((all_preds == c) & (all_labels != c))
        fn = np.sum((all_preds != c) & (all_labels == c))
        tn = np.sum((all_preds != c) & (all_labels != c))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # 召回率
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = 2 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) > 0 else 0

        per_class_metrics[c] = {
            "precision": precision,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "f1": f1,
        }

    # 宏平均
    avg_precision = np.mean([m["precision"] for m in per_class_metrics.values()])
    avg_sensitivity = np.mean([m["sensitivity"] for m in per_class_metrics.values()])
    avg_specificity = np.mean([m["specificity"] for m in per_class_metrics.values()])

    return {
        "accuracy": acc,
        "precision": avg_precision * 100,
        "sensitivity": avg_sensitivity * 100,
        "specificity": avg_specificity * 100,
        "per_class": per_class_metrics,
    }


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="因果推理引导的KAN注意力脑肿瘤分类框架 - 训练脚本"
    )
    parser.add_argument("--dataset", type=str, default="DS1",
                        choices=["DS1", "DS2", "private"],
                        help="数据集名称 (默认: DS1)")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="数据集路径（覆盖默认路径）")
    parser.add_argument("--backbone", type=str, default="resnet18",
                        help="主干网络 (默认: resnet18)")
    parser.add_argument("--attention", type=str, default="kan",
                        choices=["kan", "se", "cbam", "none"],
                        help="注意力类型 (默认: kan)")
    parser.add_argument("--epochs", type=int, default=100,
                        help="训练epochs (论文: 100)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="batch size (论文: 32)")
    parser.add_argument("--lr", type=float, default=0.01,
                        help="初始学习率 (论文: 0.01)")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="因果损失权重 α (论文推荐0.3~0.7, 默认: 0.5)")
    parser.add_argument("--cbi_threshold", type=float, default=0.65,
                        help="CBI阈值 τ (论文: 0.65)")
    parser.add_argument("--num_clusters", type=int, default=5,
                        help="K-Means聚类数 k")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子")
    parser.add_argument("--resume", type=str, default=None,
                        help="恢复训练的checkpoint路径")
    parser.add_argument("--eval_only", action="store_true",
                        help="仅评估模式，需配合 --resume")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="数据加载进程数")
    parser.add_argument("--pretrained", action="store_true", default=True,
                        help="使用ImageNet预训练权重")
    parser.add_argument("--no_causal", action="store_true",
                        help="不使用因果推理（禁用CBI和因果干预）")

    return parser.parse_args()


def main():
    """主训练函数"""
    args = parse_args()

    # 设置随机种子
    set_seed(args.seed)

    # ============ 设备配置 ============
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[配置] 使用设备: {device}")
    print(f"[配置] 数据集: {args.dataset}")
    print(f"[配置] 主干网络: {args.backbone}")
    print(f"[配置] 注意力类型: {args.attention}")
    print(f"[配置] 因果推理: {'禁用' if args.no_causal else '启用'}")

    # ============ 数据集路径 ============
    if args.data_dir:
        data_root = Path(args.data_dir)
    else:
        data_root = DATA_DIR / args.dataset

    train_dir = data_root / "train"
    test_dir = data_root / "test"

    print(f"[数据] 训练集: {train_dir}")
    print(f"[数据] 测试集: {test_dir}")

    # ============ 创建数据集 ============
    train_transform = get_transform(is_train=True)
    test_transform = get_transform(is_train=False)

    train_dataset = BrainTumorDataset(train_dir, transform=train_transform, is_train=True)
    test_dataset = BrainTumorDataset(test_dir, transform=test_transform, is_train=False)

    if len(train_dataset) == 0 or len(test_dataset) == 0:
        print(f"[错误] 数据集为空！请检查路径: {data_root}")
        print("提示：请先运行 download_datasets.py 下载数据集")
        return

    num_classes = len(train_dataset.classes)
    class_names = train_dataset.classes
    print(f"[数据] 类别数: {num_classes}, 类别: {class_names}")
    print(f"[数据] 训练集: {len(train_dataset)} 张, 测试集: {len(test_dataset)} 张")

    # ============ 因果推理模块 (论文第2.2节) ============
    train_loader = None

    if not args.no_causal:
        print("\n" + "=" * 60)
        print("初始化因果推理模块...")
        print("=" * 60)

        # 初始化 CLIP 特征提取器
        clip_extractor = CLIPFeatureExtractor(
            model_name=CLIP_CONFIG["model_name"],
            device=CLIP_CONFIG["device"],
        )

        # 创建用于CLIP特征提取的数据集（无增强）
        clip_dataset = BrainTumorDataset(
            train_dir,
            transform=clip_extractor.get_preprocess(),
            is_train=True,
        )

        if len(clip_dataset) > 0:
            # 执行因果推理流水线
            sampler, cbi_scores, causal_info = run_causal_pipeline(
                dataset=clip_dataset,
                feature_extractor=clip_extractor,
                num_clusters=args.num_clusters,
                cbi_threshold=args.cbi_threshold,
                confound_ratio=CAUSAL_CONFIG["confound_ratio"],
            )

            # 使用因果干预采样器的 DataLoader
            train_loader = DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                sampler=sampler,
                num_workers=args.num_workers,
                pin_memory=TRAIN_CONFIG["pin_memory"],
            )
            print("[数据加载] 使用因果干预采样器")
        else:
            print("[警告] CLIP数据集为空，使用普通采样")
            args.no_causal = True

    # 不使用因果推理时的普通 DataLoader
    if args.no_causal or train_loader is None:
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=TRAIN_CONFIG["pin_memory"],
        )

    # 测试集 DataLoader
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=TRAIN_CONFIG["pin_memory"],
    )

    # ============ 创建模型 ============
    print("\n" + "=" * 60)
    print("创建模型...")
    print("=" * 60)

    model = create_model(
        num_classes=num_classes,
        backbone_name=args.backbone,
        pretrained=args.pretrained,
        attention_type=args.attention,
    )
    model = model.to(device)

    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[模型] 总参数量: {total_params/1e6:.3f}M")
    print(f"[模型] 可训练参数: {trainable_params/1e6:.3f}M")

    # ============ 损失函数 & 优化器 ============
    # 因果增强损失 (论文2.4节)
    criterion = CausalEnhancementLoss(alpha=args.alpha)

    # SGD 优化器 (论文3.2节: momentum=0.9, weight_decay=0.01)
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=TRAIN_CONFIG["momentum"],
        weight_decay=TRAIN_CONFIG["weight_decay"],
    )

    # 学习率调度器（余弦退火）
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    # ============ 恢复训练 ============
    start_epoch = 0
    best_acc = 0.0

    if args.resume and os.path.isfile(args.resume):
        print(f"[加载] 恢复检查点: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_acc = checkpoint.get("best_acc", 0.0)
        print(f"[加载] 从 epoch {start_epoch} 恢复，历史最佳准确率: {best_acc:.2f}%")

    # ============ 仅评估模式 ============
    if args.eval_only:
        print("\n" + "=" * 60)
        print("评估模式...")
        print("=" * 60)
        metrics = evaluate(model, test_loader, device)
        print(f"\n[评估结果]")
        print(f"  准确率 (Acc):     {metrics['accuracy']:.2f}%")
        print(f"  精确率 (Precision): {metrics['precision']:.2f}%")
        print(f"  敏感性 (Sensitivity): {metrics['sensitivity']:.2f}%")
        print(f"  特异性 (Specificity): {metrics['specificity']:.2f}%")
        return

    # ============ 训练循环 ============
    print("\n" + "=" * 60)
    print(f"开始训练 (共 {args.epochs} epochs)...")
    print("=" * 60)

    writer = SummaryWriter(log_dir=LOG_DIR / args.dataset)

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()

        # 训练一个epoch
        avg_loss, avg_ce, avg_causal, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )

        # 学习率调整
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # 验证
        if (epoch + 1) % 5 == 0 or epoch == args.epochs - 1:
            metrics = evaluate(model, test_loader, device)
            test_acc = metrics["accuracy"]
            precision = metrics["precision"]
            sensitivity = metrics["sensitivity"]
            specificity = metrics["specificity"]

            # 保存最佳模型
            if test_acc > best_acc:
                best_acc = test_acc
                best_path = CKPT_DIR / f"{args.dataset}_best.pth"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_acc": best_acc,
                    "config": {
                        "backbone": args.backbone,
                        "attention": args.attention,
                        "num_classes": num_classes,
                        "class_names": class_names,
                    }
                }, best_path)
                print(f"  [保存] 新最佳模型! 准确率: {test_acc:.2f}% -> {best_path}")
        else:
            test_acc = precision = sensitivity = specificity = 0.0

        # 记录日志
        epoch_time = time.time() - epoch_start
        writer.add_scalar("Loss/total", avg_loss, epoch)
        writer.add_scalar("Loss/ce", avg_ce, epoch)
        writer.add_scalar("Loss/causal", avg_causal, epoch)
        writer.add_scalar("Acc/train", train_acc, epoch)
        writer.add_scalar("Acc/test", test_acc, epoch)
        writer.add_scalar("LR", current_lr, epoch)

        print(f"\nEpoch {epoch:3d}/{args.epochs} | "
              f"Loss: {avg_loss:.4f} (CE={avg_ce:.4f}, Causal={avg_causal:.4f}) | "
              f"Train Acc: {train_acc:.2f}% | "
              f"Time: {epoch_time:.1f}s | "
              f"LR: {current_lr:.6f}")

        if test_acc > 0:
            print(f"  >>> Test Acc: {test_acc:.2f}% | "
                  f"Precision: {precision:.2f}% | "
                  f"Sensitivity: {sensitivity:.2f}% | "
                  f"Specificity: {specificity:.2f}%")

    # 保存最终模型
    final_path = CKPT_DIR / f"{args.dataset}_final.pth"
    torch.save({
        "epoch": args.epochs - 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_acc": best_acc,
        "config": {
            "backbone": args.backbone,
            "attention": args.attention,
            "num_classes": num_classes,
            "class_names": class_names,
        }
    }, final_path)
    print(f"\n[保存] 最终模型: {final_path}")

    writer.close()

    print("\n" + "=" * 60)
    print(f"训练完成！最佳准确率: {best_acc:.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
