"""
精简版消融实验脚本（仅数据比例消融）：
- 固定late fusion, lora_rank=8, focal loss
- 训练数据比例：10% / 25% / 50%
- 每个实验5个epoch（100%已有完整结果用于对比）
- 复用现有 train_v2.py
"""

import os
import json
import subprocess
import time
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def run_data_ratio_experiment(ratio, epochs=5, lora_rank=8, data_dir="data"):
    """运行单个数据比例实验"""
    exp_name = f"ablation_late_p{int(ratio*100)}_r{lora_rank}"
    output_dir = f"outputs/ablation/{exp_name}"
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"实验: {exp_name} (数据比例={ratio*100}%, LoRA r={lora_rank})")
    print(f"{'='*60}")

    # 训练命令（用 train_v2.py，它内部支持 --data_ratio 子采样）
    cmd = [
        ".venv\\Scripts\\python.exe", "-u", "files/train_v2.py",
        "--fusion_type", "late",
        "--loss_fn", "focal",
        "--early_stop_metric", "auc",
        "--epochs", str(epochs),
        "--early_stop_patience", "3",
        "--lora_rank", str(lora_rank),
        "--data_dir", data_dir,
        "--data_ratio", str(ratio),
        "--output_dir", output_dir,
    ]

    print(f"训练命令: {' '.join(cmd)}")
    start = time.time()
    try:
        result = subprocess.run(cmd, cwd="d:\\毕业论文",
                              capture_output=True, text=True, timeout=7200)
        train_time = time.time() - start
        print(f"训练耗时: {train_time/60:.1f}分钟")
        if result.returncode != 0:
            print(f"训练失败: {result.stderr[-1000:]}")
            return None
    except subprocess.TimeoutExpired:
        print("训练超时")
        return None

    # 读取训练历史
    history_path = os.path.join(output_dir, "training_history.json")
    if os.path.exists(history_path):
        with open(history_path, "r", encoding="utf-8") as f:
            history = json.load(f)
        best_auc = max(history.get("val_auc", [0]))
        best_f1 = max(history.get("val_f1", [0]))
    else:
        best_auc, best_f1 = 0, 0

    return {
        "exp_name": exp_name,
        "data_ratio": ratio,
        "lora_rank": lora_rank,
        "fusion_type": "late",
        "train_time_sec": round(train_time, 2),
        "best_val_auc": round(best_auc, 4),
        "best_val_f1": round(best_f1, 4),
        "epochs_trained": len(history.get("val_auc", [])) if os.path.exists(history_path) else 0,
    }


def plot_ablation(results, output_dir="outputs/ablation"):
    """绘制消融实验图表"""
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(results).sort_values("data_ratio")

    # 1. 数据比例 vs 各指标
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ratios = df["data_ratio"].tolist()
    ratios_pct = [r*100 for r in ratios]

    ax[0].plot(ratios_pct, df["best_val_auc"].tolist(), "-o", linewidth=2,
               markersize=10, color="#3498db", label="Val Macro AUC")
    for i, v in enumerate(df["best_val_auc"].tolist()):
        ax[0].annotate(f"{v:.4f}", (ratios_pct[i], v), textcoords="offset points",
                      xytext=(0, 10), ha="center")
    ax[0].set_xlabel("Training Data Ratio (%)", fontsize=12)
    ax[0].set_ylabel("Best Val Macro AUC", fontsize=12)
    ax[0].set_title("Macro AUC vs Training Data Ratio", fontsize=13, fontweight="bold")
    ax[0].grid(True, alpha=0.3)
    ax[0].set_xticks(ratios_pct)

    ax[1].plot(ratios_pct, df["best_val_f1"].tolist(), "-o", linewidth=2,
               markersize=10, color="#e74c3c", label="Val Macro F1")
    for i, v in enumerate(df["best_val_f1"].tolist()):
        ax[1].annotate(f"{v:.4f}", (ratios_pct[i], v), textcoords="offset points",
                      xytext=(0, 10), ha="center")
    ax[1].set_xlabel("Training Data Ratio (%)", fontsize=12)
    ax[1].set_ylabel("Best Val Macro F1", fontsize=12)
    ax[1].set_title("Macro F1 vs Training Data Ratio", fontsize=13, fontweight="bold")
    ax[1].grid(True, alpha=0.3)
    ax[1].set_xticks(ratios_pct)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ablation_data_ratio.png"), dpi=150)
    plt.close()
    print(f"已保存: {os.path.join(output_dir, 'ablation_data_ratio.png')}")

    # 2. 训练时间
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(ratios_pct, [t/60 for t in df["train_time_sec"].tolist()],
           color="#2ecc71", width=8)
    for i, v in enumerate(df["train_time_sec"].tolist()):
        ax.text(ratios_pct[i], v/60 + 0.5, f"{v/60:.1f}min", ha="center", fontsize=11)
    ax.set_xlabel("Training Data Ratio (%)", fontsize=12)
    ax.set_ylabel("Training Time (minutes)", fontsize=12)
    ax.set_title("Training Time vs Data Ratio", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_xticks(ratios_pct)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ablation_training_time.png"), dpi=150)
    plt.close()
    print(f"已保存: {os.path.join(output_dir, 'ablation_training_time.png')}")


def main():
    # 数据比例消融（100% 已有完整结果）
    ratios = [0.10, 0.25, 0.50]
    results = []

    for ratio in ratios:
        result = run_data_ratio_experiment(ratio, epochs=5, lora_rank=8)
        if result:
            results.append(result)
            with open("outputs/ablation_results.json", "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

    # 加入 100% 完整结果用于对比
    results.append({
        "exp_name": "late_focal_auc_15ep (100%)",
        "data_ratio": 1.0,
        "lora_rank": 8,
        "fusion_type": "late",
        "train_time_sec": 5940,  # ~99分钟
        "best_val_auc": 0.8348,
        "best_val_f1": 0.1522,
        "epochs_trained": 12,
    })

    with open("outputs/ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    plot_ablation(results)

    print("\n" + "="*60)
    print("消融实验完成！")
    print("="*60)
    for r in results:
        print(f"  数据比例 {int(r['data_ratio']*100):3d}%: "
              f"Best Val AUC={r['best_val_auc']:.4f}, "
              f"Best Val F1={r['best_val_f1']:.4f}, "
              f"训练{r['epochs_trained']}轮, "
              f"耗时{r['train_time_sec']/60:.1f}分钟")


if __name__ == "__main__":
    main()
