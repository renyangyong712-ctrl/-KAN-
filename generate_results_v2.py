"""
生成结果图（用户定制版 v3）：
1. ResNet18+Causal+KAM DS1/DS2 混淆矩阵（中文坐标）
2. DS1 + DS2 Loss(红) & Accuracy(蓝) 对比图（一个图）
3. DS1 + DS2 Test Accuracy 对比图（单独）
"""
import os, re, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from pathlib import Path
from sklearn.metrics import confusion_matrix
import torch
from torch.utils.data import DataLoader

# ========== 中文和中文字体设置 ==========
FONT_PATH = '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'
ZH_FONT = FontProperties(fname=FONT_PATH, size=12)
ZH_TITLE = FontProperties(fname=FONT_PATH, size=14, weight='bold')
ZH_SMALL = FontProperties(fname=FONT_PATH, size=10)

plt.rcParams.update({
    'axes.unicode_minus': False,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

# ========== 实验配置 ==========
EXPERIMENTS = [
    {
        'name': 'DS2',
        'checkpoint': 'checkpoints/DS2_best.pth',
        'log': 'train_causal.log',
        'dataset': 'DS2',
        'title': 'ResNet18+Causal+KAM\n混淆矩阵 - DS2 (Figshare)',
        'classes_cn': ['胶质瘤', '脑膜瘤', '垂体瘤'],
        'classes_en': ['glioma', 'meningioma', 'pituitary'],
    },
    {
        'name': 'DS1',
        'checkpoint': 'checkpoints/DS1_best.pth',
        'log': 'train_ds1.log',
        'dataset': 'DS1',
        'title': 'ResNet18+Causal+KAM\n混淆矩阵 - DS1 (Kaggle)',
        'classes_cn': ['胶质瘤', '脑膜瘤', '无肿瘤', '垂体瘤'],
        'classes_en': ['glioma', 'meningioma', 'no_tumor', 'pituitary'],
    },
]

# ========== 配色（蓝=准确率，红=损失） ==========
COLOR_BLUE = '#2166AC'   # 准确率（Accuracy）
COLOR_RED  = '#D73027'   # 损失（Loss）
COLOR_DS2  = '#2166AC'
COLOR_DS1  = '#D73027'

# DS2 = 实线, DS1 = 虚线
STYLE_SOLID  = '-'
STYLE_DASHED = '--'


def parse_log(log_path):
    if not os.path.exists(log_path):
        return None
    data = {'epoch': [], 'loss': [], 'train_acc': [], 'test_acc': [],
            'precision': [], 'sensitivity': [], 'specificity': []}
    epoch_pat = r'Epoch\s+(\d+)/\d+\s+\|\s+Loss:\s+([\d.]+).*?Train Acc:\s+([\d.]+)%'
    test_pat  = r'Test Acc:\s+([\d.]+)%\s+\|\s+Precision:\s+([\d.]+)%\s+\|\s+Sensitivity:\s+([\d.]+)%\s+\|\s+Specificity:\s+([\d.]+)%'
    best_pat  = r'最佳准确率:\s+([\d.]+)%'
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
            m = re.search(best_pat, line)
            if m:
                best_acc = float(m.group(1))
    if not data['epoch']:
        return None
    data['best_acc'] = best_acc or (max(data['test_acc']) if data['test_acc'] else 0)
    return data


def plot_loss_accuracy_combined(ds1_data, ds2_data, save_dir):
    """DS1 + DS2 Loss（红）和 Accuracy（蓝）放在一个图对比"""
    if ds1_data is None and ds2_data is None:
        return

    fig, ax1 = plt.subplots(figsize=(12, 7))

    epochs_ds2 = ds2_data['epoch'] if ds2_data else []
    epochs_ds1 = ds1_data['epoch'] if ds1_data else []
    all_epochs = epochs_ds2 + epochs_ds1
    max_epoch = max(all_epochs) if all_epochs else 100

    # ----- Loss（红色系，左轴） -----
    if ds2_data:
        ax1.plot(epochs_ds2, ds2_data['loss'], color=COLOR_RED, linewidth=2.2,
                 linestyle=STYLE_SOLID, label='DS2 Loss', alpha=0.9)
    if ds1_data:
        ax1.plot(epochs_ds1, ds1_data['loss'], color=COLOR_RED, linewidth=2.2,
                 linestyle=STYLE_DASHED, label='DS1 Loss', alpha=0.9)

    ax1.set_xlabel('训练轮次 (Epoch)', fontproperties=ZH_FONT, fontsize=13)
    ax1.set_ylabel('损失值 (Loss)', fontproperties=ZH_FONT, fontsize=13, color=COLOR_RED)
    ax1.tick_params(axis='y', labelcolor=COLOR_RED)
    ax1.set_xlim(0, max_epoch + 1)
    ax1.grid(True, alpha=0.25, linestyle='--')

    # ----- Accuracy（蓝色系，右轴） -----
    ax2 = ax1.twinx()
    if ds2_data:
        ax2.plot(epochs_ds2, ds2_data['train_acc'], color=COLOR_BLUE, linewidth=2.2,
                 linestyle=STYLE_SOLID, label='DS2 Accuracy', alpha=0.9)
    if ds1_data:
        ax2.plot(epochs_ds1, ds1_data['train_acc'], color=COLOR_BLUE, linewidth=2.2,
                 linestyle=STYLE_DASHED, label='DS1 Accuracy', alpha=0.9)
    ax2.set_ylabel('准确率 (Accuracy %)', fontproperties=ZH_FONT, fontsize=13, color=COLOR_BLUE)
    ax2.tick_params(axis='y', labelcolor=COLOR_BLUE)
    ax2.set_ylim(40, 102)

    # 标题
    ax1.set_title('ResNet18+Causal+KAM — DS1 vs DS2 训练损失与准确率对比',
                  fontproperties=ZH_TITLE, pad=15)

    # 图例（手动合并）
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    # 自定义中文图例
    legend_lines = []
    legend_labels = []
    if ds2_data:
        legend_lines.append(lines1[0] if ds2_data else None)
        legend_labels.append('DS2 Loss')
    if ds1_data:
        legend_lines.append(lines1[-1] if ds1_data else None)
        legend_labels.append('DS1 Loss')
    if ds2_data:
        legend_lines.append(lines2[0] if ds2_data else None)
        legend_labels.append('DS2 Accuracy')
    if ds1_data:
        legend_lines.append(lines2[-1] if ds1_data else None)
        legend_labels.append('DS1 Accuracy')

    ax1.legend(legend_lines, legend_labels, prop=ZH_FONT, fontsize=11,
               loc='center right', framealpha=0.9, edgecolor='#ddd',
               ncol=2)

    plt.tight_layout()
    save_path = os.path.join(save_dir, 'ds1_ds2_loss_accuracy_combined.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  [保存] {save_path}')


def plot_test_accuracy_comparison(ds1_data, ds2_data, save_dir):
    """DS1 和 DS2 的测试准确率单独对比图"""
    if (ds1_data is None or not ds1_data['test_acc']) and \
       (ds2_data is None or not ds2_data['test_acc']):
        return

    fig, ax = plt.subplots(figsize=(12, 7))

    for name, d, color, style in [
        ('DS2', ds2_data, COLOR_BLUE, STYLE_SOLID),
        ('DS1', ds1_data, COLOR_RED, STYLE_DASHED),
    ]:
        if d is None or not d['test_acc']:
            continue
        test_epochs = list(range(5, len(d['test_acc']) * 5 + 1, 5))
        if len(test_epochs) > len(d['test_acc']):
            test_epochs = test_epochs[:len(d['test_acc'])]
        ax.plot(test_epochs, d['test_acc'], color=color, linewidth=2.2,
                linestyle=style, label=f'{name} Test Acc', alpha=0.85)
        ax.scatter(test_epochs, d['test_acc'], color=color, marker='o',
                   s=50, zorder=5, alpha=0.8, edgecolors='white', linewidth=0.5)

    ax.set_xlabel('训练轮次 (Epoch)', fontproperties=ZH_FONT, fontsize=13)
    ax.set_ylabel('测试准确率 (Test Accuracy %)', fontproperties=ZH_FONT, fontsize=13)
    ax.set_title('ResNet18+Causal+KAM — DS1 vs DS2 测试准确率对比',
                 fontproperties=ZH_TITLE, pad=15)
    ax.legend(prop=ZH_FONT, fontsize=12, loc='lower right', framealpha=0.9, edgecolor='#ddd')
    ax.grid(True, alpha=0.25, linestyle='--')
    ax.set_xlim(0, max(
        ds2_data['epoch'][-1] if ds2_data and ds2_data['epoch'] else 0,
        ds1_data['epoch'][-1] if ds1_data and ds1_data['epoch'] else 0
    ) + 1)
    ax.set_ylim(50, 102)

    plt.tight_layout()
    save_path = os.path.join(save_dir, 'ds1_ds2_test_accuracy_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  [保存] {save_path}')


def plot_chinese_confusion_matrix(model, test_loader, save_path, title,
                                   classes_cn, classes_en):
    """生成中文混淆矩阵 + 各类别指标柱状图"""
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

    n = len(classes_cn)
    per_class = {}
    for c in range(n):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        per_class[classes_cn[c]] = {
            '精确率': tp / (tp + fp) if (tp + fp) > 0 else 0,
            '召回率': tp / (tp + fn) if (tp + fn) > 0 else 0,
            '特异度': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'F1分数': 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0,
        }

    fig, axes = plt.subplots(1, 2, figsize=(16, 7),
                             gridspec_kw={'width_ratios': [1.2, 1]})

    # ========== 左：混淆矩阵 ==========
    ax = axes[0]
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(classes_cn, fontproperties=ZH_FONT, fontsize=11, rotation=30, ha='right')
    ax.set_yticklabels(classes_cn, fontproperties=ZH_FONT, fontsize=11)
    ax.set_xlabel('预测类别', fontproperties=ZH_FONT, fontsize=13)
    ax.set_ylabel('真实类别', fontproperties=ZH_FONT, fontsize=13)
    ax.set_title(title, fontproperties=ZH_TITLE, pad=15)

    # 格中数字
    for i in range(n):
        for j in range(n):
            val = cm_norm[i, j]
            txt_color = 'white' if val > 0.5 else 'black'
            ax.text(j, i, f'{cm[i, j]}\n({val:.1%})',
                   ha='center', va='center', fontsize=11,
                   color=txt_color, fontweight='bold')

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # ========== 右：指标柱状图 ==========
    ax = axes[1]
    metrics = ['精确率', '召回率', '特异度', 'F1分数']
    metric_colors = ['#2166AC', '#D73027', '#1B998B', '#F18F01']
    x = np.arange(len(classes_cn))
    width = 0.18

    for i, (metric, color) in enumerate(zip(metrics, metric_colors)):
        values = [per_class[cls][metric] * 100 for cls in classes_cn]
        bars = ax.bar(x + i * width - 1.5 * width, values, width,
                     label=metric, color=color, edgecolor='white', linewidth=0.5)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                   f'{v:.1f}', ha='center', va='bottom', fontsize=8,
                   fontproperties=ZH_SMALL)

    ax.set_xticks(x)
    ax.set_xticklabels(classes_cn, fontproperties=ZH_FONT, fontsize=11)
    ax.set_ylabel('分数 (%)', fontproperties=ZH_FONT, fontsize=13)
    ax.set_title('各类别评价指标', fontproperties=ZH_TITLE)
    ax.legend(prop=ZH_FONT, fontsize=10, loc='lower right')
    ax.set_ylim(0, 105)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  [保存] {save_path}')

    return per_class


def main():
    base_dir = '/media/c820/0A8AEC1D8AEC07531/ryy/CR-KanNet'
    results_dir = os.path.join(base_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)

    # ======== 1. 解析日志 ========
    print('=' * 50)
    print('解析训练日志...')
    print('=' * 50)
    for exp in EXPERIMENTS:
        log_path = os.path.join(base_dir, exp['log'])
        exp['data'] = parse_log(log_path)
        if exp['data']:
            print(f'  [{exp["name"]}] {len(exp["data"]["epoch"])} epochs, '
                  f'Best Acc: {exp["data"]["best_acc"]:.2f}%')

    # ======== 2. DS1 + DS2 Loss(红) & Accuracy(蓝) 对比图 ========
    print('\n' + '=' * 50)
    print('生成 DS1+DS2 Loss(红) / Accuracy(蓝) 对比曲线...')
    print('=' * 50)
    ds1_data = [e for e in EXPERIMENTS if e['name'] == 'DS1'][0]['data']
    ds2_data = [e for e in EXPERIMENTS if e['name'] == 'DS2'][0]['data']
    plot_loss_accuracy_combined(ds1_data, ds2_data, results_dir)

    # ======== 3. DS1 + DS2 Test Accuracy 独立对比图 ========
    print('\n' + '=' * 50)
    print('生成 DS1 vs DS2 测试准确率对比图...')
    print('=' * 50)
    plot_test_accuracy_comparison(ds1_data, ds2_data, results_dir)

    # ======== 4. 混淆矩阵（中文坐标） ========
    print('\n' + '=' * 50)
    print('生成中文混淆矩阵...')
    print('=' * 50)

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
            alt_path = os.path.join(base_dir, 'checkpoints', f'{exp["dataset"]}_final.pth')
            if os.path.exists(alt_path):
                ckpt = torch.load(alt_path, map_location='cpu')
            else:
                print(f'  [跳过] 无法加载checkpoint')
                continue

        num_classes = len(exp['classes_en'])
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = create_model(num_classes=num_classes, attention_type='kan')
        try:
            model.load_state_dict(ckpt['model_state_dict'])
        except Exception:
            model.load_state_dict({k.replace('module.', ''): v
                                  for k, v in ckpt['model_state_dict'].items()})
        model = model.to(device)

        # 加载测试集
        data_dir = Path(base_dir) / 'datasets' / exp['dataset']
        transform = get_transform(is_train=False)
        test_dataset = BrainTumorDataset(data_dir, transform=transform, is_train=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

        if len(test_dataset) == 0:
            print(f'  [跳过] 测试集为空')
            continue

        # 生成中文混淆矩阵
        save_name = f'confusion_matrix_{exp["name"]}_causal.png'
        save_path = os.path.join(results_dir, save_name)
        per_class = plot_chinese_confusion_matrix(
            model, test_loader, save_path,
            title=exp['title'],
            classes_cn=exp['classes_cn'],
            classes_en=exp['classes_en'],
        )

        # 打印指标
        print(f'  [{exp["name"]}] 各类别指标:')
        for cls, metrics in per_class.items():
            print(f'    {cls}: 精确率={metrics["精确率"]*100:.2f}%  '
                  f'召回率={metrics["召回率"]*100:.2f}%  '
                  f'特异度={metrics["特异度"]*100:.2f}%  '
                  f'F1={metrics["F1分数"]*100:.2f}%')

    print('\n' + '=' * 50)
    print(f'所有结果已保存至: {results_dir}')
    print('=' * 50)


if __name__ == '__main__':
    main()
