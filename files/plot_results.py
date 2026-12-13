"""绘制训练和评估结果图表"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
import pandas as pd
import numpy as np
from pathlib import Path

# 中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 读取数据
with open('outputs/late_fusion/training_history.json') as f:
    history = json.load(f)

with open('outputs/late_fusion/test_eval_results.json') as f:
    test_metrics = json.load(f)

per_class = test_metrics['metrics']['per_class']
macro_avg = test_metrics['metrics']['macro_avg']
micro_avg = test_metrics['metrics']['micro_avg']

# 标签中文名映射
label_names_cn = {
    'cardiomegaly': '心影增大',
    'effusion': '胸腔积液',
    'pneumonia': '肺炎',
    'pneumothorax': '气胸',
    'nodule': '肺结节',
    'edema': '肺水肿',
    'atelectasis': '肺不张',
    'no_finding': '正常',
}

labels_en = list(per_class.keys())
labels_cn = [label_names_cn.get(l, l) for l in labels_en]

# ========== 图1: 训练曲线 ==========
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

epochs = range(1, len(history['train_loss']) + 1)

# Loss
axes[0].plot(epochs, history['train_loss'], 'b-o', linewidth=2, markersize=8)
axes[0].set_title('Training Loss', fontsize=14)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].grid(True, alpha=0.3)

# Val AUC
axes[1].plot(epochs, history['val_auc'], 'r-s', linewidth=2, markersize=8)
axes[1].set_title('Validation AUC', fontsize=14)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('AUC')
axes[1].grid(True, alpha=0.3)
axes[1].set_ylim(0.8, 0.9)

# Val F1
axes[2].plot(epochs, history['val_f1'], 'g-^', linewidth=2, markersize=8)
axes[2].set_title('Validation F1', fontsize=14)
axes[2].set_xlabel('Epoch')
axes[2].set_ylabel('F1')
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/late_fusion/training_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("已保存: training_curves.png")

# ========== 图2: 测试集逐类指标（2行3列） ==========
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

metrics_to_plot = ['AUC', 'F1', 'Accuracy', 'Precision', 'Recall']
metric_labels = ['AUC', 'F1 Score', 'Accuracy', 'Precision', 'Recall']

for idx, (metric, label) in enumerate(zip(metrics_to_plot, metric_labels)):
    ax = axes[idx // 3, idx % 3]
    values = [per_class[l][metric] for l in labels_en]
    colors = ['#e74c3c' if v < 0.5 else '#3498db' for v in values]
    bars = ax.barh(labels_cn, values, color=colors, alpha=0.8)
    ax.set_xlim(0, 1)
    ax.set_xlabel(label)
    ax.set_title(f'Test Set - {label}', fontsize=13)
    ax.grid(True, alpha=0.3, axis='x')
    
    # 添加数值标签
    for i, v in enumerate(values):
        ax.text(v + 0.02, i, f'{v:.3f}', va='center', fontsize=9)

# 隐藏最后一个空子图
axes[1, 2].set_visible(False)

plt.tight_layout()
plt.savefig('outputs/late_fusion/test_per_class_metrics.png', dpi=150, bbox_inches='tight')
plt.close()
print("已保存: test_per_class_metrics.png")

# ========== 图3: 宏平均 vs 微平均 ==========
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 宏平均
macro_vals = [macro_avg[m] for m in ['AUC', 'F1', 'Accuracy', 'Precision', 'Recall']]
axes[0].bar(['AUC', 'F1', 'Acc', 'Prec', 'Rec'], macro_vals, color='#2ecc71', alpha=0.8)
axes[0].set_title('Macro Average', fontsize=14)
axes[0].set_ylim(0, 1)
for i, v in enumerate(macro_vals):
    axes[0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=10)

# 微平均
micro_vals = [micro_avg[m] for m in ['F1', 'Accuracy', 'Precision', 'Recall']]
axes[1].bar(['F1', 'Acc', 'Prec', 'Rec'], micro_vals, color='#3498db', alpha=0.8)
axes[1].set_title('Micro Average', fontsize=14)
axes[1].set_ylim(0, 1)
for i, v in enumerate(micro_vals):
    axes[1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig('outputs/late_fusion/aggregate_metrics.png', dpi=150, bbox_inches='tight')
plt.close()
print("已保存: aggregate_metrics.png")

# ========== 图4: 标签分布 ==========
df = pd.read_csv('data/metadata.csv')
label_cols = list(per_class.keys())
counts = df[label_cols].sum()

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.bar(counts.index.map(lambda x: label_names_cn.get(x, x)), counts.values, 
              color=['#e74c3c' if c < 200 else '#3498db' for c in counts.values], alpha=0.8)
ax.set_title('Label Distribution in Dataset', fontsize=14)
ax.set_ylabel('Count')
ax.grid(True, alpha=0.3, axis='y')

# 添加数值标签
for bar, count in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 50,
            f'{count}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('outputs/late_fusion/label_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("已保存: label_distribution.png")

# ========== 图5: ROC曲线示意（用AUC值表示） ==========
fig, ax = plt.subplots(figsize=(10, 6))

auc_values = [per_class[l]['AUC'] for l in labels_en]
sorted_idx = np.argsort(auc_values)[::-1]
sorted_labels_en = [labels_en[i] for i in sorted_idx]
sorted_labels_cn = [label_names_cn.get(l, l) for l in sorted_labels_en]
sorted_aucs = [auc_values[i] for i in sorted_idx]

colors = ['#27ae60' if a >= 0.85 else '#f39c12' if a >= 0.75 else '#e74c3c' for a in sorted_aucs]
bars = ax.barh(sorted_labels_cn, sorted_aucs, color=colors, alpha=0.8)
ax.set_xlabel('AUC')
ax.set_title('Test Set AUC by Class (Sorted)', fontsize=14)
ax.set_xlim(0, 1)
ax.axvline(x=0.85, color='green', linestyle='--', alpha=0.5, label='Good (≥0.85)')
ax.axvline(x=0.75, color='orange', linestyle='--', alpha=0.5, label='Moderate (0.75-0.85)')
ax.axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='Random (0.5)')
ax.legend()
ax.grid(True, alpha=0.3, axis='x')

for i, (a, l) in enumerate(zip(sorted_aucs, sorted_labels_cn)):
    ax.text(a + 0.02, i, f'{a:.3f}', va='center', fontsize=10)

plt.tight_layout()
plt.savefig('outputs/late_fusion/roc_auc_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("已保存: roc_auc_comparison.png")

print("\n所有图表已生成完毕！")
