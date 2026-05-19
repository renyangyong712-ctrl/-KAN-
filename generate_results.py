"""
生成训练结果图：混淆矩阵、训练曲线、指标对比
支持 DS1/DS2/Causal 三种实验
"""

import os, re, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report
import torch
from torch.utils.data import DataLoader

# 设置中文和美观样式
plt.rcParams.update({
    'font.size': 12,
    'axes.unicode_minus': False,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': 'DejaVu Sans',
})

# 配色方案
COLORS = {
    'blue': '#2E86AB',
    'red': '#A23B72',
    'green': '#3C887E',
    'orange': '#F18F01',
    'purple': '#6B4E87',
    'teal': '#1B998B',
    'gray': '#8D99AE',
    'light_blue': '#B5D8EB',
    'light_red': '#E8B4C8',
    'cmap': 'Blues',
}

EXPERIMENTS = [
    {
        'name': 'DS2 Baseline',
        'checkpoint': 'checkpoints/DS2_best.pth',
        'log': 'train_ds2.log',
        'dataset': 'DS2',
        'label': 'KAM (Baseline)',
        'color': COLORS['blue'],
    },
    {
        'name': 'DS2 Causal',
        'checkpoint': 'checkpoints/DS2_best.pth',  # same best from causal run
        'log': 'train_causal.log',
        'dataset': 'DS2',
        'label': 'Causal + KAM',
        'color': COLORS['red'],
    },
    {
        'name': 'DS1',
        'checkpoint': 'checkpoints/DS1_best.pth',
        'log': 'train_ds1.log',
        'dataset': 'DS1',
        'label': 'KAM (DS1)',
        'color': COLORS['green'],
    },
]


def parse_log(log_path):
    """解析训练日志，提取每个epoch的指标"""
    if not os.path.exists(log_path):
        print(f'  [跳过] 日志不存在: {log_path}')
        return None

    data = {
        'epoch': [], 'loss': [], 'train_acc': [],
        'test_acc': [], 'precision': [], 'sensitivity': [], 'specificity': [],
    }

    epoch_pat = r'Epoch\s+(\d+)/\d+\s+\|\s+Loss:\s+([\d.]+).*?Train Acc:\s+([\d.]+)%'
    test_pat  = r'Test Acc:\s+([\d.]+)%\s+\|\s+Precision:\s+([\d.]+)%\s+\|\s+Sensitivity:\s+([\d.]+)%\s+\|\s+Specificity:\s+([\d.]+)%'
    final_acc_pattern = r'最佳准确率:\s+([\d.]+)%'

    best_acc = None
    with open(log_path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            m = re.search(epoch_pat, line)
            if m:
                data['epoch'].append(int(m.group(1)))
                data['loss'].append(float(m.group(2)))
                data['train_acc'].append(float(m.group(3)))

            m = re.search(test_pat, line)
            if m:
                data['test_acc'].append(float(m.group(1)))
                data['precision'].append(float(m.group(2)))
                data['sensitivity'].append(float(m.group(3)))
                data['specificity'].append(float(m.group(4)))

            m = re.search(final_acc_pattern, line)
            if m:
                best_acc = float(m.group(1))

    if not data['epoch']:
        return None

    data['best_acc'] = best_acc or (max(data['test_acc']) if data['test_acc'] else 0)
    return data


def plot_training_curves(all_data, save_dir):
    """训练损失 & 准确率曲线（三组并排对比）"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for exp_data in all_data:
        if exp_data is None:
            continue
        label = exp_data['label']
        color = exp_data['color']
        d = exp_data['data']
        if d is None:
            continue
        epochs = d['epoch']

        # Loss 曲线
        axes[0].plot(epochs, d['loss'], color=color, linewidth=1.8,
                     label=f'{label} (Best: {d["best_acc"]:.2f}%)', alpha=0.85)
        axes[0].set_xlabel('Epoch', fontsize=13)
        axes[0].set_ylabel('Loss', fontsize=13)
        axes[0].set_title('Training Loss', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=10, framealpha=0.9, edgecolor='#ddd')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_xlim(0, max(epochs))

        # Accuracy 曲线
        axes[1].plot(epochs, d['train_acc'], color=color, linewidth=1.8,
                     linestyle='-', alpha=0.7, label=f'{label} (Train)')
        if d['test_acc']:
            # 采样测试点（每5个epoch）
            test_epochs = list(range(5, len(d['test_acc']) * 5 + 1, 5))
            if len(test_epochs) > len(d['test_acc']):
                test_epochs = test_epochs[:len(d['test_acc'])]
            axes[1].scatter(test_epochs, d['test_acc'], color=color,
                           marker='o', s=30, zorder=5, alpha=0.8)
            axes[1].plot(test_epochs, d['test_acc'], color=color,
                        linewidth=1.5, linestyle='--', alpha=0.6,
                        label=f'{label} (Test)')

    axes[1].set_xlabel('Epoch', fontsize=13)
    axes[1].set_ylabel('Accuracy (%)', fontsize=13)
    axes[1].set_title('Training & Test Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10, framealpha=0.9, edgecolor='#ddd')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(0, max(d['epoch']) if d else 100)

    plt.tight_layout()
    save_path = os.path.join(save_dir, 'training_curves.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  [保存] {save_path}')


def plot_confusion_matrix(model, test_loader, class_names, save_path, title='Confusion Matrix'):
    """生成混淆矩阵"""
    model.eval()
    device = next(model.parameters()).device
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    cm = confusion_matrix(all_labels, all_preds)
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)

    # 计算指标
    n_classes = len(class_names)
    per_class = {}
    for c in range(n_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        per_class[class_names[c]] = {
            'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
            'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'f1': 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0,
        }

    fig, axes = plt.subplots(1, 2, figsize=(16, 7),
                             gridspec_kw={'width_ratios': [1.2, 1]})

    # 左：混淆矩阵
    ax = axes[0]
    im = ax.imshow(cm_norm, cmap=COLORS['cmap'], vmin=0, vmax=1)

    n = len(class_names)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, fontsize=11, rotation=30, ha='right')
    ax.set_yticklabels(class_names, fontsize=11)
    ax.set_xlabel('Predicted Label', fontsize=13)
    ax.set_ylabel('True Label', fontsize=13)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)

    # 在格子中写数字
    for i in range(n):
        for j in range(n):
            val = cm_norm[i, j]
            color = 'white' if val > 0.5 else 'black'
            ax.text(j, i, f'{cm[i, j]}\n({val:.1%})',
                   ha='center', va='center', fontsize=10, color=color, fontweight='bold')

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 右：各类别指标柱状图
    ax = axes[1]
    metrics = ['precision', 'recall', 'specificity', 'f1']
    x = np.arange(len(class_names))
    width = 0.18
    colors_metrics = [COLORS['blue'], COLORS['green'], COLORS['orange'], COLORS['purple']]

    for i, metric in enumerate(metrics):
        values = [per_class[cls][metric] * 100 for cls in class_names]
        bars = ax.bar(x + i * width - 1.5 * width, values, width,
                     label=metric.capitalize(), color=colors_metrics[i],
                     edgecolor='white', linewidth=0.5)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                   f'{v:.1f}', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, fontsize=11)
    ax.set_ylabel('Score (%)', fontsize=13)
    ax.set_title('Per-class Metrics', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='lower right')
    ax.set_ylim(0, 105)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  [保存] {save_path}')

    return per_class


def plot_metrics_comparison(all_experiments, save_dir):
    """各组实验的测试指标对比柱状图"""
    exp_names = []
    accs, precs, sens, specs = [], [], [], []

    for exp in all_experiments:
        if exp['data'] and exp['data']['test_acc']:
            exp_names.append(exp['label'])
            d = exp['data']
            # 取最后5个epoch的平均
            n = min(5, len(d['test_acc']))
            accs.append(np.mean(d['test_acc'][-n:]))
            precs.append(np.mean(d['precision'][-n:]) if len(d['precision']) >= n else d['precision'][-1])
            sens.append(np.mean(d['sensitivity'][-n:]) if len(d['sensitivity']) >= n else d['sensitivity'][-1])
            specs.append(np.mean(d['specificity'][-n:]) if len(d['specificity']) >= n else d['specificity'][-1])

    if not exp_names:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(exp_names))
    width = 0.2
    metrics_data = [
        ('Accuracy', accs, COLORS['blue']),
        ('Precision', precs, COLORS['green']),
        ('Sensitivity', sens, COLORS['orange']),
        ('Specificity', specs, COLORS['purple']),
    ]

    for i, (name, vals, color) in enumerate(metrics_data):
        bars = ax.bar(x + i * width - 1.5 * width, vals, width,
                     label=name, color=color, edgecolor='white', linewidth=0.8)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                   f'{v:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(exp_names, fontsize=12)
    ax.set_ylabel('Score (%)', fontsize=13)
    ax.set_title('Model Performance Comparison', fontsize=15, fontweight='bold')
    ax.legend(fontsize=11, loc='lower right')
    ax.set_ylim(90, 102)
    ax.grid(True, axis='y', alpha=0.3)

    # 标注论文参考线
    ax.axhline(y=98.86, color=COLORS['red'], linestyle='--', alpha=0.4, linewidth=1)
    ax.text(len(exp_names)-0.5, 98.86, 'Paper (DS2)', fontsize=9, color=COLORS['red'], alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'metrics_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  [保存] {save_dir}/metrics_comparison.png')


def main():
    base_dir = '/media/c820/0A8AEC1D8AEC07531/ryy/CR-KanNet'
    results_dir = os.path.join(base_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)

    # 1. 解析日志
    print('=' * 60)
    print('解析训练日志...')
    print('=' * 60)

    for exp in EXPERIMENTS:
        log_path = os.path.join(base_dir, exp['log'])
        exp['data'] = parse_log(log_path)
        if exp['data']:
            print(f'  [{exp["name"]}] {len(exp["data"]["epoch"])} epochs, '
                  f'Best Acc: {exp["data"]["best_acc"]:.2f}%')
        else:
            print(f'  [{exp["name"]}] [无数据]')

    # 2. 训练曲线（所有实验对比）
    print('\n' + '=' * 60)
    print('生成训练曲线对比图...')
    print('=' * 60)
    plot_training_curves(EXPERIMENTS, results_dir)

    # 3. 对比柱状图
    print('\n' + '=' * 60)
    print('生成指标对比图...')
    print('=' * 60)
    plot_metrics_comparison(EXPERIMENTS, results_dir)

    # 4. 逐模型生成混淆矩阵
    print('\n' + '=' * 60)
    print('生成混淆矩阵...')
    print('=' * 60)

    sys.path.insert(0, base_dir)
    from models.backbone import create_model
    from data.dataset import BrainTumorDataset, get_transform

    for exp in EXPERIMENTS:
        ckpt_path = os.path.join(base_dir, exp['checkpoint'])
        if not os.path.exists(ckpt_path):
            print(f'  [跳过] checkpoint不存在: {ckpt_path}')
            continue

        print(f'\n  [{exp["name"]}] 加载模型...')
        try:
            ckpt = torch.load(ckpt_path, map_location='cpu')
        except Exception:
            # causal run uses same ckpt name, try causal checkpoint
            alt_path = os.path.join(base_dir, 'checkpoints/DS2_final.pth')
            if os.path.exists(alt_path):
                ckpt = torch.load(alt_path, map_location='cpu')
            else:
                print(f'  [跳过] 无法加载checkpoint')
                continue

        cfg = ckpt.get('config', {})
        num_classes = cfg.get('num_classes', 3 if exp['dataset'] == 'DS2' else 4)
        class_names = cfg.get('class_names', [])

        if not class_names:
            class_names = ['glioma', 'meningioma', 'pituitary']
            if exp['dataset'] == 'DS1':
                class_names.append('no_tumor')

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = create_model(
            num_classes=num_classes,
            attention_type='kan',
        )
        try:
            model.load_state_dict(ckpt['model_state_dict'])
        except Exception:
            model.load_state_dict({k.replace('module.', ''): v
                                  for k, v in ckpt['model_state_dict'].items()})
        model = model.to(device)

        # 加载测试集（BrainTumorDataset根据is_train自动拼接train/test子目录）
        data_dir = Path(base_dir) / 'datasets' / exp['dataset']
        transform = get_transform(is_train=False)
        test_dataset = BrainTumorDataset(data_dir, transform=transform, is_train=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

        if len(test_dataset) == 0:
            print(f'  [跳过] 测试集为空')
            continue

        # 生成混淆矩阵
        save_name = f'confusion_matrix_{exp["dataset"].lower()}_{exp["name"].lower().replace(" ", "_")}.png'
        save_path = os.path.join(results_dir, save_name)
        per_class = plot_confusion_matrix(
            model, test_loader, class_names, save_path,
            title=f'Confusion Matrix - {exp["label"]}'
        )

        # 打印指标
        print(f'  [{exp["name"]}] 各类别指标:')
        for cls, metrics in per_class.items():
            print(f'    {cls:12s}: P={metrics["precision"]*100:.2f}% '
                  f'R={metrics["recall"]*100:.2f}% '
                  f'Sp={metrics["specificity"]*100:.2f}% '
                  f'F1={metrics["f1"]*100:.2f}%')

    # 5. 生成汇总报告
    print('\n' + '=' * 60)
    print('生成汇总报告...')
    print('=' * 60)

    report_path = os.path.join(results_dir, 'summary_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('=' * 70 + '\n')
        f.write('  CR-KanNet 脑肿瘤分类 - 实验结果汇总\n')
        f.write('  Dataset: DS1(Kaggle) / DS2(Figshare)\n')
        f.write('=' * 70 + '\n\n')

        for exp in EXPERIMENTS:
            d = exp['data']
            if d is None:
                continue
            f.write(f'--- {exp["name"]} ({exp["label"]}) ---\n')
            f.write(f'  数据集: {exp["dataset"]}\n')
            f.write(f'  Epochs: {len(d["epoch"])}\n')
            f.write(f'  最佳准确率: {d["best_acc"]:.2f}%\n')
            if d['test_acc']:
                last_n = min(5, len(d['test_acc']))
                avg_acc = np.mean(d['test_acc'][-last_n:])
                avg_prec = np.mean(d['precision'][-last_n:])
                avg_sens = np.mean(d['sensitivity'][-last_n:])
                avg_spec = np.mean(d['specificity'][-last_n:])
                f.write(f'  最后{last_n}轮平均:\n')
                f.write(f'    Accuracy:   {avg_acc:.2f}%\n')
                f.write(f'    Precision:  {avg_prec:.2f}%\n')
                f.write(f'    Sensitivity:{avg_sens:.2f}%\n')
                f.write(f'    Specificity:{avg_spec:.2f}%\n')
            f.write('\n')

        f.write('=' * 70 + '\n')
        f.write('  论文参考 (DS2): Acc=98.86%, Pre=98.80%, Sen=98.70%, Spe=99.40%\n')
        f.write('  论文参考 (DS1): Acc=99.92%, Pre=99.92%, Sen=99.92%, Spe=99.98%\n')
        f.write('=' * 70 + '\n')

    print(f'  [保存] {report_path}')
    print('\n' + '=' * 60)
    print(f'所有结果已保存至: {results_dir}')
    print('=' * 60)


if __name__ == '__main__':
    main()
