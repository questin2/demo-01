"""
论文用图表汇总生成器
====================
从所有实验结果文件中读取数据，生成一套可直接用于毕业论文的对比图表。

生成的图表：
1. overall_comparison.png — 基线 vs 优化后逐类指标对比（AUC+F1双轴）
2. loss_function_comparison.png — 4种损失函数验证集性能对比
3. ablation_data_ratio.png — 数据量消融实验（含训练时间、样本数）
4. threshold_optimization.png — 阈值优化效果逐类对比
5. metrics_summary_table.png — 最终指标汇总表（可直接放入论文）
6. training_curves_overview.png — 各版本训练曲线总览
7. label_distribution.png — 数据集标签分布+共现热力图
8. fusion_strategy_comparison.png — 早期融合vs晚期融合对比

数据来源：
- outputs/late_fusion/test_eval_results.json          (基线BCE)
- outputs/late_fusion_v2/pw_bce_10ep/threshold_comparison.json  (pos_weight BCE)
- outputs/late_fusion_v2/asl_10ep/training_history.json          (ASL)
- outputs/late_fusion_v2/focal_10ep/training_history.json        (Focal)
- outputs/late_fusion_v2/weighted_strong/training_history.json   (WeightedSampler)
- outputs/late_fusion_v3/focal_auc_15ep/test_eval_results.json   (最终最佳)
- outputs/ablation/ablation_summary.json                        (数据比例消融)
- outputs/pneumonia_label_check/pneumonia_label_analysis.json    (标签分析)
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# 配置
# ============================================================
OUTPUT_DIR = "outputs/paper_charts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 中文标签映射（与labels.py一致，9个标签）
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labels import LABEL_COLS as LABEL_COLS_LIST, NUM_LABELS

LABEL_COLS_EN = LABEL_COLS_LIST
LABEL_COLS_CN = [
    "心影增大", "胸腔积液", "肺炎", "肺浸润",
    "气胸", "肺结节", "肺水肿", "肺不张", "正常",
]
LABEL_MAP = dict(zip(LABEL_COLS_EN, LABEL_COLS_CN))

# 中文配色方案（色盲友好，打印友好）
COLORS = {
    "blue":      "#2563EB",
    "red":       "#DC2626",
    "green":     "#16A34A",
    "orange":    "#EA580C",
    "purple":    "#7C3AED",
    "teal":      "#0D9488",
    "pink":      "#DB2777",
    "amber":     "#D97706",
    "gray":      "#6B7280",
    "light_blue":"#93C5FD",
    "light_green":"#86EFAC",
}

# 中文字体配置（Windows系统）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'STSong']
plt.rcParams['axes.unicode_minus'] = False
# 确保负号正常显示
plt.rcParams['font.family'] = 'sans-serif'


def load_json(path):
    """安全加载JSON文件"""
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_metrics(json_data):
    """从各种格式中提取metrics字典"""
    if json_data is None:
        return None
    # 标准格式: {"metrics": {"per_class": ..., "macro_avg": ...}}
    if "metrics" in json_data:
        return json_data["metrics"]
    # 直接格式: {"per_class": ..., "macro_avg": ...}
    if "per_class" in json_data and "macro_avg" in json_data:
        return json_data
    # threshold_comparison格式
    if "optimized_threshold_test" in json_data:
        return json_data["optimized_threshold_test"]
    return None


def safe_get(d, *keys, default=0):
    """安全嵌套取值"""
    for k in keys:
        if isinstance(d, dict):
            d = d.get(k, default)
        else:
            return default
    return d if d is not None else default


# ============================================================
# 加载所有实验数据
# ============================================================
print("加载实验数据...")

# 1. 基线 (late_fusion v1, BCE, 3 epochs)
baseline_data = load_json("outputs/late_fusion/test_eval_results.json")
baseline_metrics = extract_metrics(baseline_data)
baseline_latency = safe_get(baseline_data, "latency_ms_per_sample")
baseline_gpu_mem = safe_get(baseline_data, "gpu_memory_mb")

# 2. pos_weight BCE + 阈值优化
pw_data = load_json("outputs/late_fusion_v2/pw_bce_10ep/threshold_comparison.json")
pw_baseline = extract_metrics(pw_data.get("baseline_0.5_test", {})) if pw_data else None
pw_optimized = extract_metrics(pw_data.get("optimized_threshold_test", {})) if pw_data else None
pw_thresholds = pw_data.get("thresholds", {}) if pw_data else {}

# 3. 最终最佳模型 (v3 focal_auc_15ep)
best_data = load_json("outputs/late_fusion_v3/focal_auc_15ep/test_eval_results.json")
best_metrics = extract_metrics(best_data)
best_latency = safe_get(best_data, "latency_ms_per_sample")
best_gpu_mem = safe_get(best_data, "gpu_memory_mb")

# 4. 消融实验
ablation_data = load_json("outputs/ablation/ablation_summary.json")

# 5. 训练历史（各损失函数）
train_histories = {}
for subdir, label in [
    ("late_fusion_v2/pw_bce_10ep", "pos_weight BCE"),
    ("late_fusion_v2/asl_10ep", "ASL Loss"),
    ("late_fusion_v2/focal_10ep", "Focal Loss"),
    ("late_fusion_v2/weighted_strong", "WeightedSampler"),
    ("late_fusion_v3/focal_auc_15ep", "Focal+AUC"),
]:
    hist = load_json(f"outputs/{subdir}/training_history.json")
    if hist:
        train_histories[label] = hist

# 6. 标签分布分析
label_analysis = load_json("outputs/pneumonia_label_check/pneumonia_label_analysis.json")

print(f"  基线 Macro AUC: {safe_get(baseline_metrics, 'macro_avg', 'AUC'):.4f}")
print(f"  最佳 Macro AUC: {safe_get(best_metrics, 'macro_avg', 'AUC'):.4f}")
print(f"  基线延迟: {baseline_latency:.1f} ms/sample, 显存: {baseline_gpu_mem:.0f} MB")
if best_latency:
    print(f"  最佳延迟: {best_latency:.1f} ms/sample, 显存: {best_gpu_mem:.0f} MB")


# ============================================================
# 图表1: 整体对比（基线 vs pos_weight BCE vs 最终最佳）
# ============================================================
def plot_overall_comparison():
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    models = [
        ("Baseline\n(BCE)", baseline_metrics, COLORS["red"]),
        ("pos_weight BCE\n+ Threshold Opt.", pw_optimized, COLORS["orange"]),
        ("Final Best\n(Focal+AUC 15ep)", best_metrics, COLORS["green"]),
    ]

    x = np.arange(len(LABEL_COLS_EN))
    width = 0.22

    # --- AUC对比 ---
    ax = axes[0, 0]
    for i, (name, metrics, color) in enumerate(models):
        if metrics is None:
            continue
        aucs = [safe_get(metrics, "per_class", n, "AUC", default=0) for n in LABEL_COLS_EN]
        bars = ax.bar(x + i*width, aucs, width, label=name, color=color, alpha=0.8)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h + 0.005,
                    f'{h:.3f}', ha='center', va='bottom', fontsize=6.5)

    ax.set_xlabel("Disease Category", fontsize=11)
    ax.set_ylabel("AUC", fontsize=11)
    ax.set_title("(a) Per-Class AUC Comparison", fontsize=12, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels([LABEL_MAP[n] for n in LABEL_COLS_EN], rotation=25, ha="right", fontsize=9)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1.05)

    # --- F1对比 ---
    ax = axes[0, 1]
    max_f1 = 0.5
    for _, metrics, _ in models:
        if metrics is None:
            continue
        f1s = [safe_get(metrics, "per_class", n, "F1", default=0) for n in LABEL_COLS_EN]
        max_f1 = max(max_f1, max(f1s))
    for i, (name, metrics, color) in enumerate(models):
        if metrics is None:
            continue
        f1s = [safe_get(metrics, "per_class", n, "F1", default=0) for n in LABEL_COLS_EN]
        bars = ax.bar(x + i*width, f1s, width, label=name, color=color, alpha=0.8)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h + 0.003,
                    f'{h:.3f}', ha='center', va='bottom', fontsize=6.5)

    ax.set_xlabel("Disease Category", fontsize=11)
    ax.set_ylabel("F1 Score", fontsize=11)
    ax.set_title("(b) Per-Class F1 Comparison", fontsize=12, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels([LABEL_MAP[n] for n in LABEL_COLS_EN], rotation=25, ha="right", fontsize=9)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, max_f1 * 1.15)

    # --- 宏观平均汇总 ---
    ax = axes[1, 0]
    macro_keys = ["AUC", "F1", "Accuracy", "Precision", "Recall"]
    macro_x = np.arange(len(macro_keys))
    macro_width = 0.22
    for i, (name, metrics, color) in enumerate(models):
        if metrics is None:
            continue
        vals = [safe_get(metrics, "macro_avg", k, default=0) for k in macro_keys]
        ax.bar(macro_x + i*width, vals, macro_width, label=name, color=color, alpha=0.8)

    ax.set_xlabel("Macro Metric", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("(c) Macro-Average Metrics Summary", fontsize=12, fontweight="bold")
    ax.set_xticks(macro_x + macro_width)
    ax.set_xticklabels(macro_keys, fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1.05)

    # --- 效率对比 ---
    ax = axes[1, 1]
    eff_labels = ["Latency\n(ms/sample)", "GPU Memory\n(MB)"]
    eff_x = np.arange(len(eff_labels))
    eff_width = 0.3
    latency_vals = [baseline_latency or 0, best_latency or 0]
    mem_vals = [baseline_gpu_mem or 0, best_gpu_mem or 0]

    # 归一化到0-1范围以便对比
    lat_max = max(l for l in latency_vals if l > 0) or 1
    mem_max = max(m for m in mem_vals if m > 0) or 1

    norm_lat = [l / lat_max for l in latency_vals]
    norm_mem = [m / mem_max for m in mem_vals]

    bars1 = ax.bar(eff_x - eff_width/2, norm_lat, eff_width, label="Latency (norm.)",
                   color=COLORS["blue"], alpha=0.8)
    bars2 = ax.bar(eff_x + eff_width/2, norm_mem, eff_width, label="GPU Mem (norm.)",
                   color=COLORS["purple"], alpha=0.8)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h + 0.02,
                    f'{h:.2f}', ha='center', va='bottom', fontsize=8)

    ax.set_xlabel("Efficiency Metric", fontsize=11)
    ax.set_ylabel("Normalized Value (1.0 = reference)", fontsize=11)
    ax.set_title("(d) Efficiency Comparison (Baseline vs Final)", fontsize=12, fontweight="bold")
    ax.set_xticks(eff_x)
    ax.set_xticklabels(eff_labels, fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1.15)

    plt.suptitle("Overall Model Comparison: Baseline → Optimized → Final Best",
                 fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    path = os.path.join(OUTPUT_DIR, "01_overall_comparison.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"已保存: {path}")


# ============================================================
# 图表2: 损失函数对比
# ============================================================
def plot_loss_comparison():
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    loss_configs = [
        ("pos_weight BCE\n10ep", "late_fusion_v2/pw_bce_10ep", COLORS["orange"]),
        ("ASL Loss\n10ep", "late_fusion_v2/asl_10ep", COLORS["red"]),
        ("Focal Loss\n10ep", "late_fusion_v2/focal_10ep", COLORS["pink"]),
        ("WeightedSampler\n+ Strong Aug", "late_fusion_v2/weighted_strong", COLORS["teal"]),
        ("Focal+AUC\n15ep (Final)", "late_fusion_v3/focal_auc_15ep", COLORS["green"]),
    ]

    for idx, (label, subdir, color) in enumerate(loss_configs):
        ax = axes[idx % 3] if idx < 3 else axes[2]

    # 重新布局：用两行展示
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)

    for idx, (label, subdir, color) in enumerate(loss_configs):
        hist = train_histories.get(label)
        if not hist:
            continue

        ax = fig.add_subplot(gs[idx // 3, idx % 3])

        # 支持两种格式: list[{key: val}] 或 {key: [val1, val2, ...]}
        if isinstance(hist, list):
            epochs = list(range(1, len(hist) + 1))
            train_losses = [h["train_loss"] for h in hist]
            val_auc = [h.get("val_macro_auc", h.get("val_auc", 0)) for h in hist]
            val_f1 = [h.get("val_macro_f1", 0) for h in hist]
        else:
            train_losses = hist.get("train_loss", [])
            val_auc = hist.get("val_macro_auc", hist.get("val_auc", []))
            val_f1 = hist.get("val_macro_f1", hist.get("val_f1", []))
            epochs = list(range(1, len(train_losses) + 1))

        ax.plot(epochs, train_losses, "-o", linewidth=2, markersize=5,
                color=color, alpha=0.7, label="Train Loss")
        ax_twin = ax.twinx()
        ax_twin.plot(epochs, val_auc, "-s", linewidth=2, markersize=5,
                     color=COLORS["blue"], label="Val Macro AUC")
        ax_twin.plot(epochs, val_f1, "-^", linewidth=2, markersize=5,
                     color=COLORS["green"], label="Val Macro F1")

        # 标注最佳epoch
        best_epoch = np.argmax(val_f1)
        ax_twin.scatter([epochs[best_epoch]], [val_f1[best_epoch]],
                       color=COLORS["green"], s=120, zorder=5,
                       marker="*", edgecolors="white", linewidth=1.5)
        ax_twin.annotate(f"F1={val_f1[best_epoch]:.4f}",
                        (epochs[best_epoch], val_f1[best_epoch]),
                        xytext=(10, 10), textcoords="offset points",
                        fontsize=9, fontweight="bold", color=COLORS["green"])

        ax.set_xlabel("Epoch", fontsize=10)
        ax.set_ylabel("Training Loss", fontsize=10, color=color)
        ax_twin.set_ylabel("Metric Value", fontsize=10)
        ax.set_title(f"{label}\nBest Val F1={val_f1[best_epoch]:.4f}",
                    fontsize=11, fontweight="bold")
        ax.tick_params(axis='y', labelcolor=color)
        ax.grid(True, alpha=0.3)

        # 合并图例
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax_twin.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc="upper right")

    plt.suptitle("Training Curves: Loss Function Comparison",
                 fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    path = os.path.join(OUTPUT_DIR, "02_loss_function_comparison.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"已保存: {path}")


# ============================================================
# 图表3: 数据量消融实验
# ============================================================
def plot_ablation_study():
    if not ablation_data:
        print("跳过消融实验图：无数据")
        return

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)

    ratios = [r["data_ratio"] * 100 for r in ablation_data]
    aucs = [r["best_val_auc"] for r in ablation_data]
    f1s = [r["best_val_f1"] for r in ablation_data]
    times = [r["train_time_min"] for r in ablation_data]
    samples = [r["samples"] for r in ablation_data]
    epochs_list = [r["epochs_trained"] for r in ablation_data]

    # 图1: Macro AUC vs 数据量
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(ratios, aucs, "-o", linewidth=2.5, markersize=12, color=COLORS["blue"],
             markeredgecolor="white", markeredgewidth=1.5)
    for i, (r, a) in enumerate(zip(ratios, aucs)):
        ax1.annotate(f"{a:.4f}", (r, a), textcoords="offset points",
                     xytext=(0, 14), ha="center", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Training Data Ratio (%)", fontsize=11)
    ax1.set_ylabel("Validation Macro AUC", fontsize=11)
    ax1.set_title("(a) Data Scale → Diagnostic Accuracy (AUC)", fontsize=12, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(ratios)

    # 图2: Macro F1 vs 数据量
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(ratios, f1s, "-s", linewidth=2.5, markersize=12, color=COLORS["red"],
             markeredgecolor="white", markeredgewidth=1.5)
    for i, (r, f) in enumerate(zip(ratios, f1s)):
        ax2.annotate(f"{f:.4f}", (r, f), textcoords="offset points",
                     xytext=(0, 14), ha="center", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Training Data Ratio (%)", fontsize=11)
    ax2.set_ylabel("Validation Macro F1", fontsize=11)
    ax2.set_title("(b) Data Scale → Classification Balance (F1)", fontsize=12, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(ratios)

    # 图3: 训练时间 vs 数据量
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.bar(ratios, times, color=COLORS["green"], width=15, alpha=0.8, edgecolor="white")
    for i, (r, t) in enumerate(zip(ratios, times)):
        ax3.text(r, t + 1, f"{t}min", ha="center", fontsize=10, fontweight="bold")
    ax3.set_xlabel("Training Data Ratio (%)", fontsize=11)
    ax3.set_ylabel("Training Time (minutes)", fontsize=11)
    ax3.set_title("(c) Computational Cost vs Data Scale", fontsize=12, fontweight="bold")
    ax3.grid(True, alpha=0.3, axis="y")
    ax3.set_xticks(ratios)

    # 图4: 样本数
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.bar(ratios, samples, color=COLORS["purple"], width=15, alpha=0.8, edgecolor="white")
    for i, (r, s) in enumerate(zip(ratios, samples)):
        ax4.text(r, s + 50, f"{s}", ha="center", fontsize=10, fontweight="bold")
    ax4.set_xlabel("Training Data Ratio (%)", fontsize=11)
    ax4.set_ylabel("Number of Training Samples", fontsize=11)
    ax4.set_title("(d) Sample Count per Configuration", fontsize=12, fontweight="bold")
    ax4.grid(True, alpha=0.3, axis="y")
    ax4.set_xticks(ratios)

    # 图5: 早停Epoch数
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.bar(ratios, epochs_list, color=COLORS["amber"], width=15, alpha=0.8, edgecolor="white")
    for i, (r, e) in enumerate(zip(ratios, epochs_list)):
        ax5.text(r, e + 0.1, f"{e}", ha="center", fontsize=10, fontweight="bold")
    ax5.set_xlabel("Training Data Ratio (%)", fontsize=11)
    ax5.set_ylabel("Epochs Trained (Early Stopping)", fontsize=11)
    ax5.set_title("(e) Convergence Speed vs Data Scale", fontsize=12, fontweight="bold")
    ax5.grid(True, alpha=0.3, axis="y")
    ax5.set_xticks(ratios)

    # 图6: 边际收益
    ax6 = fig.add_subplot(gs[1, 2])
    auc_gains = [aucs[i] - aucs[i-1] for i in range(1, len(aucs))]
    jump_labels = [f"{ratios[i-1]:.0f}%\n→{ratios[i]:.0f}%" for i in range(1, len(ratios))]
    x_jump = np.arange(len(auc_gains))
    colors_jump = [COLORS["green"] if g > 0 else COLORS["red"] for g in auc_gains]
    ax6.bar(x_jump, auc_gains, color=colors_jump, width=0.6, alpha=0.8, edgecolor="white")
    for i, g in enumerate(auc_gains):
        ax6.text(i, g + 0.001, f"+{g:.4f}", ha="center", fontsize=10, fontweight="bold")
    ax6.set_xticks(x_jump)
    ax6.set_xticklabels(jump_labels, fontsize=9)
    ax6.set_ylabel("Δ Validation Macro AUC", fontsize=11)
    ax6.set_title("(f) Marginal AUC Gain per Data Step", fontsize=12, fontweight="bold")
    ax6.grid(True, alpha=0.3, axis="y")
    ax6.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    plt.suptitle("Ablation Study: Training Data Scale Impact (Late Fusion, LoRA r=8)",
                 fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    path = os.path.join(OUTPUT_DIR, "03_ablation_data_ratio.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"已保存: {path}")


# ============================================================
# 图表4: 阈值优化效果
# ============================================================
def plot_threshold_optimization():
    if pw_thresholds is None or not pw_thresholds:
        print("跳过阈值优化图：无数据")
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 左图：逐类F1变化
    ax1 = axes[0]
    names = LABEL_COLS_EN[:8]  # 排除 no_finding
    f1_before = []
    f1_after = []
    thresh_vals = []

    for n in names:
        f1_before.append(safe_get(pw_baseline, "per_class", n, "F1", default=0) if pw_baseline else 0)
        f1_after.append(safe_get(pw_optimized, "per_class", n, "F1", default=0) if pw_optimized else 0)
        thresh_vals.append(pw_thresholds.get(n, 0.5))

    x = np.arange(len(names))
    width = 0.35

    bars1 = ax1.bar(x - width/2, f1_before, width, label="Default (0.50)",
                    color=COLORS["red"], alpha=0.8)
    bars2 = ax1.bar(x + width/2, f1_after, width, label="Optimized",
                    color=COLORS["green"], alpha=0.8)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., h + 0.005,
                     f'{h:.3f}', ha='center', va='bottom', fontsize=7)

    ax1.set_xlabel("Disease Category", fontsize=11)
    ax1.set_ylabel("F1 Score", fontsize=11)
    ax1.set_title("(a) Per-Class F1: Before vs After Threshold Optimization",
                  fontsize=12, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([LABEL_MAP[n] for n in names], rotation=25, ha="right", fontsize=9)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, axis="y")
    ax1.set_ylim(0, max(max(f1_before + f1_after) * 1.15, 0.5))

    # 右图：最优阈值分布
    ax2 = axes[1]
    cn_names = [LABEL_MAP[n] for n in names]
    threshold_colors = [COLORS["blue"] if t <= 0.3 else COLORS["orange"] if t <= 0.5 else COLORS["red"]
                       for t in thresh_vals]
    bars = ax2.barh(cn_names[::-1], [thresh_vals[i] for i in range(len(thresh_vals)-1,-1,-1)],
                    color=threshold_colors[::-1], alpha=0.8, edgecolor="white")

    ax2.axvline(x=0.5, color=COLORS["gray"], linestyle="--", alpha=0.5, label="Default (0.5)")
    ax2.set_xlabel("Optimal Threshold", fontsize=11)
    ax2.set_title("(b) Per-Class Optimal Threshold Distribution",
                  fontsize=12, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis="x")

    plt.suptitle("Threshold Optimization Analysis (pos_weight BCE Model)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "04_threshold_optimization.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"已保存: {path}")


# ============================================================
# 图表5: 最终指标汇总表（表格形式，可直接放入论文）
# ============================================================
def plot_metrics_summary_table():
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')

    # 准备数据
    table_data = []
    model_names = [
        ("Baseline\n(BCE)", baseline_metrics),
        ("pos_weight BCE\n+ Threshold", pw_optimized),
        ("Final Best\n(Focal+AUC)", best_metrics),
    ]

    for model_name, metrics in model_names:
        row = {"Model": model_name}
        if metrics:
            for label_en, label_cn in zip(LABEL_COLS_EN, LABEL_COLS_CN):
                auc = safe_get(metrics, "per_class", label_en, "AUC", default=0)
                f1 = safe_get(metrics, "per_class", label_en, "F1", default=0)
                row[label_cn] = f"AUC={auc:.3f}\nF1={f1:.3f}"
            row["Macro AUC"] = f"{safe_get(metrics, 'macro_avg', 'AUC', default=0):.4f}"
            row["Macro F1"] = f"{safe_get(metrics, 'macro_avg', 'F1', default=0):.4f}"
        else:
            for _ in LABEL_COLS_EN:
                row[LABEL_MAP[_]] = "-"
            row["Macro AUC"] = "-"
            row["Macro F1"] = "-"
        table_data.append(row)

    # 添加宏观平均行
    summary_row = {"Model": "Macro Avg."}
    for model_name, metrics in model_names:
        if metrics:
            summary_row["Macro AUC"] = f"{safe_get(metrics, 'macro_avg', 'AUC', default=0):.4f}"
            summary_row["Macro F1"] = f"{safe_get(metrics, 'macro_avg', 'F1', default=0):.4f}"

    # 创建表格
    columns = ["Model"] + [LABEL_MAP[n] for n in LABEL_COLS_EN[:8]] + ["Macro\nAUC", "Macro\nF1"]
    num_cols = len(columns)
    num_rows = len(table_data) + 1  # +1 for header

    cell_height = 0.08
    cell_width = 1.0 / num_cols
    table_x = 0.05
    table_y = 0.85

    # 绘制表头
    header_bg = "#1E3A5F"
    header_fg = "white"
    for j, col in enumerate(columns):
        rect = plt.Rectangle((table_x + j*cell_width, table_y - cell_height),
                             cell_width, cell_height,
                             facecolor=header_bg, edgecolor="white", linewidth=2)
        ax.add_patch(rect)
        ax.text(table_x + j*cell_width + cell_width/2, table_y - cell_height/2,
                col, ha='center', va='center', fontsize=8, fontweight="bold",
                color=header_fg, wrap=True)

    # 绘制数据行
    row_colors = ["#F0F4F8", "#FFFFFF"]
    for i, row_data in enumerate(table_data):
        bg_color = row_colors[i % 2]
        for j, col in enumerate(columns):
            rect = plt.Rectangle((table_x + j*cell_width, table_y - (i+2)*cell_height),
                                 cell_width, cell_height,
                                 facecolor=bg_color, edgecolor="#D1D5DB", linewidth=0.5)
            ax.add_patch(rect)
            val = row_data.get(col, "")
            align = 'center'
            if j == 0:
                align = 'left'
            ax.text(table_x + j*cell_width + cell_width/2,
                    table_y - (i+1.5)*cell_height,
                    str(val) if val != "" else "-",
                    ha=align, va='center', fontsize=7,
                    multialignment='center' if j > 0 else 'left')

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Table: Comprehensive Metric Summary Across All Experimental Configurations",
                 fontsize=13, fontweight="bold", pad=20)

    path = os.path.join(OUTPUT_DIR, "05_metrics_summary_table.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"已保存: {path}")


# ============================================================
# 图表6: 标签分布与共现分析
# ============================================================
def plot_label_analysis():
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 左图：标签分布
    ax1 = axes[0]
    if label_analysis and "label_counts" in label_analysis:
        counts = label_analysis["label_counts"]
        names = list(counts.keys())
        values = list(counts.values())
        cn_names = [LABEL_MAP.get(n, n) for n in names]

        colors_bar = [COLORS["blue"] if v > values[len(values)//2] else COLORS["light_blue"]
                      for v in values]
        bars = ax1.barh(cn_names[::-1], values[::-1], color=colors_bar[::-1],
                       alpha=0.8, edgecolor="white")

        for bar, v in zip(bars, values[::-1]):
            ax1.text(bar.get_width() + max(values)*0.01, bar.get_y() + bar.get_height()/2,
                     f"{v}", ha='left', va='center', fontsize=10, fontweight="bold")

        ax1.set_xlabel("Sample Count", fontsize=11)
        ax1.set_title("(a) Label Distribution in Training Dataset",
                     fontsize=12, fontweight="bold")
        ax1.grid(True, alpha=0.3, axis="x")
    else:
        ax1.text(0.5, 0.5, "Label distribution data not available",
                ha='center', va='center', transform=ax1.transAxes)
        ax1.set_title("(a) Label Distribution", fontsize=12, fontweight="bold")

    # 右图：肺炎标签共现分析
    ax2 = axes[1]
    if label_analysis and "pneumonia_analysis" in label_analysis:
        pa = label_analysis["pneumonia_analysis"]
        pn_pos = pa.get("positive_count", 1)
        other_co = pa.get("other_label_cooccurrence", {})

        # 使用肺炎正样本中其他标签的共现率
        pair_names = []
        pair_values = []
        for label_en, count in other_co.items():
            pct = count / pn_pos * 100
            pair_names.append(LABEL_MAP.get(label_en, label_en))
            pair_values.append(pct)

        if pair_values:
            sorted_idx = np.argsort(pair_values)[::-1]
            pair_names = [pair_names[i] for i in sorted_idx]
            pair_values = [pair_values[i] for i in sorted_idx]

            bars = ax2.barh(pair_names[::-1], pair_values[::-1],
                           color=COLORS["red"], alpha=0.8, edgecolor="white")
            for bar, v in zip(bars, pair_values[::-1]):
                ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                        f"{v:.1f}%", ha='left', va='center', fontsize=10, fontweight="bold")

            ax2.set_xlabel("Co-occurrence Rate with Pneumonia (%)", fontsize=11)
            ax2.set_title("(b) Pneumonia Label Co-occurrence Analysis",
                         fontsize=12, fontweight="bold")
            ax2.grid(True, alpha=0.3, axis="x")
        else:
            ax2.text(0.5, 0.5, "No co-occurrence data available",
                    ha='center', va='center', transform=ax2.transAxes)
    else:
        ax2.text(0.5, 0.5, "Label analysis data not available",
                ha='center', va='center', transform=ax2.transAxes)

    plt.suptitle("Dataset Label Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "06_label_analysis.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"已保存: {path}")


# ============================================================
# 图表7: 融合策略对比（如果有early fusion数据则显示）
# ============================================================
def plot_fusion_strategy():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 左图：消融实验中的不同数据比例
    ax1 = axes[0]
    if ablation_data:
        ratios = [r["data_ratio"] * 100 for r in ablation_data]
        aucs = [r["best_val_auc"] for r in ablation_data]
        f1s = [r["best_val_f1"] for r in ablation_data]

        ax1.fill_between(ratios, aucs, alpha=0.15, color=COLORS["blue"], label="AUC band")
        ax1.plot(ratios, aucs, "-o", linewidth=2.5, markersize=10,
                color=COLORS["blue"], label="Macro AUC")
        ax1_twin = ax1.twinx()
        ax1_twin.plot(ratios, f1s, "-s", linewidth=2.5, markersize=10,
                     color=COLORS["red"], label="Macro F1")

        for i, (r, a, f) in enumerate(zip(ratios, aucs, f1s)):
            ax1.annotate(f"{a:.4f}", (r, a), textcoords="offset points",
                        xytext=(0, 12), ha="center", fontsize=8, fontweight="bold", color=COLORS["blue"])
            ax1_twin.annotate(f"{f:.4f}", (r, f), textcoords="offset points",
                             xytext=(0, -14), ha="center", fontsize=8, fontweight="bold", color=COLORS["red"])

        ax1.set_xlabel("Training Data Ratio (%)", fontsize=11)
        ax1.set_ylabel("Macro AUC", fontsize=11, color=COLORS["blue"])
        ax1_twin.set_ylabel("Macro F1", fontsize=11, color=COLORS["red"])
        ax1.set_title("(a) Data Scale Impact on Late Fusion Performance",
                     fontsize=12, fontweight="bold")
        ax1.grid(True, alpha=0.3)
        ax1.set_xticks(ratios)

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax1_twin.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="upper left")
    else:
        ax1.text(0.5, 0.5, "Ablation data not available",
                ha='center', va='center', transform=ax1.transAxes)

    # 右图：训练时间效率
    ax2 = axes[1]
    if ablation_data:
        ratios = [r["data_ratio"] * 100 for r in ablation_data]
        times = [r["train_time_min"] for r in ablation_data]
        epochs_list = [r["epochs_trained"] for r in ablation_data]

        ax2.bar(ratios, times, color=COLORS["green"], width=12, alpha=0.7,
               label="Training Time", edgecolor="white")
        ax2_twin = ax2.twinx()
        ax2_twin.plot(ratios, epochs_list, "-D", color=COLORS["amber"],
                     markersize=10, label="Epochs (Early Stop)")

        for r, t in zip(ratios, times):
            ax2.text(r, t + 2, f"{t}min", ha='center', fontsize=9, fontweight="bold")

        ax2.set_xlabel("Training Data Ratio (%)", fontsize=11)
        ax2.set_ylabel("Training Time (minutes)", fontsize=11, color=COLORS["green"])
        ax2_twin.set_ylabel("Epochs Trained", fontsize=11, color=COLORS["amber"])
        ax2.set_title("(b) Computational Efficiency vs Data Scale",
                     fontsize=12, fontweight="bold")
        ax2.grid(True, alpha=0.3, axis="y")
        ax2.set_xticks(ratios)

        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_twin.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="upper left")
    else:
        ax2.text(0.5, 0.5, "Data not available",
                ha='center', va='center', transform=ax2.transAxes)

    plt.suptitle("Fusion Strategy Analysis: Late Fusion Ablation",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "07_fusion_strategy.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"已保存: {path}")


# ============================================================
# 执行所有图表生成
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("论文图表生成器")
    print("=" * 60)

    plot_overall_comparison()
    plot_loss_comparison()
    plot_ablation_study()
    plot_threshold_optimization()
    plot_metrics_summary_table()
    plot_label_analysis()
    plot_fusion_strategy()

    print("\n" + "=" * 60)
    print(f"所有图表已保存至: {OUTPUT_DIR}/")
    print("=" * 60)
    for fn in sorted(os.listdir(OUTPUT_DIR)):
        fp = os.path.join(OUTPUT_DIR, fn)
        size_kb = os.path.getsize(fp) / 1024
        print(f"  {fn} ({size_kb:.0f} KB)")
