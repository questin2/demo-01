"""
汇总消融实验结果并生成对比图表
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 各实验结果（从训练历史中提取）
results = [
    {
        "exp_name": "10% (534 samples)",
        "data_ratio": 0.10,
        "samples": 534,
        "best_val_auc": 0.7309,
        "best_val_f1": 0.0879,
        "train_time_min": 9,
        "epochs_trained": 5,
    },
    {
        "exp_name": "25% (1337 samples)",
        "data_ratio": 0.25,
        "samples": 1337,
        "best_val_auc": 0.7684,
        "best_val_f1": 0.0952,
        "train_time_min": 15,
        "epochs_trained": 5,
    },
    {
        "exp_name": "50% (2674 samples)",
        "data_ratio": 0.50,
        "samples": 2674,
        "best_val_auc": 0.8012,
        "best_val_f1": 0.0937,
        "train_time_min": 30,
        "epochs_trained": 5,
    },
    {
        "exp_name": "100% (5349 samples)",
        "data_ratio": 1.0,
        "samples": 5349,
        "best_val_auc": 0.8348,
        "best_val_f1": 0.1522,
        "train_time_min": 99,
        "epochs_trained": 12,
    },
]

# 保存 JSON
os.makedirs("outputs/ablation", exist_ok=True)
with open("outputs/ablation/ablation_summary.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# === 绘制对比图 ===
fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

# 图1: 数据量 vs Macro AUC
ax1 = fig.add_subplot(gs[0, 0])
ratios = [r["data_ratio"]*100 for r in results]
aucs = [r["best_val_auc"] for r in results]
ax1.plot(ratios, aucs, "-o", linewidth=2.5, markersize=12, color="#3498db")
for i, v in enumerate(aucs):
    ax1.annotate(f"{v:.4f}", (ratios[i], v), textcoords="offset points",
                 xytext=(0, 12), ha="center", fontsize=11, fontweight="bold")
ax1.set_xlabel("Training Data Ratio (%)", fontsize=12)
ax1.set_ylabel("Best Val Macro AUC", fontsize=12)
ax1.set_title("Macro AUC vs Training Data Ratio", fontsize=13, fontweight="bold")
ax1.grid(True, alpha=0.3)
ax1.set_xticks(ratios)
ax1.set_ylim(0.7, 0.85)

# 图2: 数据量 vs Macro F1
ax2 = fig.add_subplot(gs[0, 1])
f1s = [r["best_val_f1"] for r in results]
ax2.plot(ratios, f1s, "-o", linewidth=2.5, markersize=12, color="#e74c3c")
for i, v in enumerate(f1s):
    ax2.annotate(f"{v:.4f}", (ratios[i], v), textcoords="offset points",
                 xytext=(0, 12), ha="center", fontsize=11, fontweight="bold")
ax2.set_xlabel("Training Data Ratio (%)", fontsize=12)
ax2.set_ylabel("Best Val Macro F1", fontsize=12)
ax2.set_title("Macro F1 vs Training Data Ratio", fontsize=13, fontweight="bold")
ax2.grid(True, alpha=0.3)
ax2.set_xticks(ratios)

# 图3: 数据量 vs 训练时间
ax3 = fig.add_subplot(gs[0, 2])
times = [r["train_time_min"] for r in results]
ax3.bar(ratios, times, color="#2ecc71", width=8, alpha=0.8)
for i, v in enumerate(times):
    ax3.text(ratios[i], v + 1, f"{v}min", ha="center", fontsize=11, fontweight="bold")
ax3.set_xlabel("Training Data Ratio (%)", fontsize=12)
ax3.set_ylabel("Training Time (minutes)", fontsize=12)
ax3.set_title("Training Time vs Data Ratio", fontsize=13, fontweight="bold")
ax3.grid(True, alpha=0.3, axis="y")
ax3.set_xticks(ratios)

# 图4: 数据量 vs 样本数（log scale）
ax4 = fig.add_subplot(gs[1, 0])
samples = [r["samples"] for r in results]
ax4.plot(ratios, samples, "-s", linewidth=2.5, markersize=12, color="#9b59b6")
for i, v in enumerate(samples):
    ax4.annotate(f"{v}", (ratios[i], v), textcoords="offset points",
                 xytext=(0, 12), ha="center", fontsize=10)
ax4.set_xlabel("Training Data Ratio (%)", fontsize=12)
ax4.set_ylabel("Number of Training Samples", fontsize=12)
ax4.set_title("Sample Count vs Data Ratio", fontsize=13, fontweight="bold")
ax4.grid(True, alpha=0.3)
ax4.set_xticks(ratios)

# 图5: 数据量 vs epoch 训练时间
ax5 = fig.add_subplot(gs[1, 1])
epochs = [r["epochs_trained"] for r in results]
ax5.bar(ratios, epochs, color="#f39c12", width=8, alpha=0.8)
for i, v in enumerate(epochs):
    ax5.text(ratios[i], v + 0.1, f"{v}", ha="center", fontsize=11, fontweight="bold")
ax5.set_xlabel("Training Data Ratio (%)", fontsize=12)
ax5.set_ylabel("Epochs Trained", fontsize=12)
ax5.set_title("Epochs Trained vs Data Ratio", fontsize=13, fontweight="bold")
ax5.grid(True, alpha=0.3, axis="y")
ax5.set_xticks(ratios)
ax5.set_ylim(0, 15)

# 图6: 性能收益曲线
ax6 = fig.add_subplot(gs[1, 2])
auc_gain = [aucs[i] - aucs[i-1] for i in range(1, len(aucs))]
data_growth = [(results[i]["samples"] - results[i-1]["samples"]) / results[i-1]["samples"] * 100
               for i in range(1, len(results))]
gain_labels = [f"{results[i-1]['data_ratio']*100:.0f}%→{results[i]['data_ratio']*100:.0f}%"
               for i in range(1, len(results))]
ax6.plot(range(len(auc_gain)), auc_gain, "-o", linewidth=2.5, markersize=10, color="#1abc9c")
for i, v in enumerate(auc_gain):
    ax6.annotate(f"+{v:.4f}", (i, v), textcoords="offset points",
                 xytext=(0, 10), ha="center", fontsize=10, fontweight="bold")
ax6.set_xticks(range(len(auc_gain)))
ax6.set_xticklabels(gain_labels, rotation=15, ha="right")
ax6.set_ylabel("Δ Macro AUC", fontsize=12)
ax6.set_title("Marginal AUC Gain per Data Increment", fontsize=13, fontweight="bold")
ax6.grid(True, alpha=0.3)
ax6.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

plt.suptitle("Data Ratio Ablation Study (Late Fusion, LoRA r=8, Focal Loss)",
             fontsize=15, fontweight="bold", y=1.00)
plt.tight_layout()
plt.savefig("outputs/ablation/ablation_data_ratio.png", dpi=150, bbox_inches="tight")
plt.close()
print("已保存: outputs/ablation/ablation_data_ratio.png")

# === Late vs Early Fusion 对比图 ===
fig, ax = plt.subplots(figsize=(10, 6))
fusion_results = {
    "Late Fusion (100% data)": 0.8319,
    "Early Fusion (100% data)": 0.7791,
}
colors = ["#3498db", "#e74c3c"]
bars = ax.bar(fusion_results.keys(), fusion_results.values(), color=colors, alpha=0.8)
for bar, v in zip(bars, fusion_results.values()):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.005, f"{v:.4f}",
            ha="center", fontsize=13, fontweight="bold")
ax.set_ylabel("Test Macro AUC", fontsize=12)
ax.set_title("Late Fusion vs Early Fusion (Test Set, 100% Data)",
             fontsize=13, fontweight="bold")
ax.set_ylim(0.7, 0.9)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("outputs/ablation/fusion_strategy_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("已保存: outputs/ablation/fusion_strategy_comparison.png")

# === 打印汇总表 ===
print("\n" + "="*80)
print("消融实验结果汇总（Late Fusion, LoRA r=8, Focal Loss）")
print("="*80)
print(f"{'数据比例':<12} {'样本数':<10} {'Macro AUC':<12} {'Macro F1':<12} {'训练时间':<10} {'Epochs':<8}")
print("-"*80)
for r in results:
    print(f"{r['data_ratio']*100:>5.0f}%       {r['samples']:>5d}      {r['best_val_auc']:.4f}       "
          f"{r['best_val_f1']:.4f}       {r['train_time_min']}min      {r['epochs_trained']}")

print("\n" + "="*80)
print("融合策略对比（Test Set, 100% Data）")
print("="*80)
for name, v in fusion_results.items():
    print(f"  {name:<30}: Macro AUC = {v:.4f}")
print(f"  Late vs Early 差距: +{fusion_results['Late Fusion (100% data)'] - fusion_results['Early Fusion (100% data)']:.4f}")
