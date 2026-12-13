"""
生成修复后的对比图表：
- overall_comparison.png（优化前 vs 优化后，中文标签）
- threshold_impact.png（阈值优化效果）
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 中文字体配置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

LABEL_COLS_CN = {
    'cardiomegaly': '心影增大',
    'effusion': '胸腔积液',
    'pneumonia': '肺炎',
    'infiltration': '肺浸润',
    'pneumothorax': '气胸',
    'nodule': '肺结节',
    'edema': '肺水肿',
    'atelectasis': '肺不张',
    'no_finding': '正常',
}

LABEL_COLS = list(LABEL_COLS_CN.keys())


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_overall_comparison(before_metrics, after_metrics, save_path):
    """绘制优化前后逐类 F1/AUC 对比"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    x = np.arange(len(LABEL_COLS))
    width = 0.35

    # 左图：优化前
    ax = axes[0]
    per_class_before = before_metrics.get("per_class", {})
    f1_before = [per_class_before.get(n, {}).get("F1", 0) for n in LABEL_COLS]
    auc_before = [per_class_before.get(n, {}).get("AUC", 0) for n in LABEL_COLS]

    bars1 = ax.bar(x - width/2, f1_before, width, label="F1", color="#e74c3c", alpha=0.85)
    bars2 = ax.bar(x + width/2, auc_before, width, label="AUC", color="#3498db", alpha=0.85)
    ax.set_title("Before Optimization\n(Baseline BCE)", fontsize=15, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL_COLS_CN[n] for n in LABEL_COLS], rotation=30, ha="right", fontsize=10)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h + 0.01,
                    f'{h:.2f}', ha='center', va='bottom', fontsize=7)

    # 右图：优化后
    ax = axes[1]
    per_class_after = after_metrics.get("per_class", {})
    f1_after = [per_class_after.get(n, {}).get("F1", 0) for n in LABEL_COLS]
    auc_after = [per_class_after.get(n, {}).get("AUC", 0) for n in LABEL_COLS]

    bars3 = ax.bar(x - width/2, f1_after, width, label="F1", color="#27ae60", alpha=0.85)
    bars4 = ax.bar(x + width/2, auc_after, width, label="AUC", color="#f39c12", alpha=0.85)
    ax.set_title("After Optimization\n(pos_weight BCE + Threshold)", fontsize=15, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL_COLS_CN[n] for n in LABEL_COLS], rotation=30, ha="right", fontsize=10)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1)

    for bars in [bars3, bars4]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h + 0.01,
                    f'{h:.2f}', ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"整体对比图已保存至: {save_path}")


def plot_threshold_impact(threshold_data, save_path):
    """绘制阈值优化效果对比"""
    fig, ax = plt.subplots(figsize=(14, 7))

    baseline = threshold_data["baseline_0.5_test"]["per_class"]
    optimized = threshold_data["optimized_threshold_test"]["per_class"]
    thresholds = threshold_data["thresholds"]

    names = LABEL_COLS
    f1_before = [baseline.get(n, {}).get("F1", 0) for n in names]
    f1_after = [optimized.get(n, {}).get("F1", 0) for n in names]

    x = np.arange(len(names))
    width = 0.35

    bars1 = ax.bar(x - width/2, f1_before, width, label="Threshold=0.5", color="#e74c3c", alpha=0.85)
    bars2 = ax.bar(x + width/2, f1_after, width, label="Optimized Threshold", color="#27ae60", alpha=0.85)

    ax.set_title("Per-Class F1: Default vs Optimized Threshold", fontsize=15, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL_COLS_CN[n] for n in names], rotation=30, ha="right", fontsize=10)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h + 0.01,
                    f'{h:.3f}', ha='center', va='bottom', fontsize=7)

    # 添加阈值标注
    for i, t in enumerate(thresholds.values()):
        ax.annotate(f't={t:.2f}', xy=(i, 0.97), ha='center', fontsize=7, color='#666')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"阈值优化图已保存至: {save_path}")


def main():
    output_dir = "outputs/report_fixed"
    os.makedirs(output_dir, exist_ok=True)

    # 加载数据
    baseline_path = "outputs/late_fusion/test_eval_results.json"
    baseline = load_json(baseline_path)
    if not baseline:
        print(f"ERROR: {baseline_path} not found")
        return

    threshold_path = "outputs/late_fusion_v2/pw_bce_10ep/threshold_comparison.json"
    threshold_data = load_json(threshold_path)
    if not threshold_data:
        print(f"ERROR: {threshold_path} not found")
        return

    before_metrics = baseline["metrics"]
    after_metrics = threshold_data["optimized_threshold_test"]

    print(f"Before Macro F1: {before_metrics['macro_avg']['F1']}")
    print(f"After Macro F1:  {after_metrics['macro_avg']['F1']}")
    print(f"After per_class F1: {[(k, v['F1']) for k, v in after_metrics['per_class'].items()]}")

    plot_overall_comparison(before_metrics, after_metrics, os.path.join(output_dir, "overall_comparison.png"))
    plot_threshold_impact(threshold_data, os.path.join(output_dir, "threshold_impact.png"))

    print(f"\n修复后的图表已保存至: {output_dir}")


if __name__ == "__main__":
    main()
