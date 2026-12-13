"""
消融实验脚本：
1. 训练数据比例消融：10% / 25% / 50% / 100%
2. LoRA秩值消融：r = 8 / 16 / 32
3. 早期融合 vs 晚期融合对比

输出：JSON结果 + 可视化图表
"""

import os
import json
import argparse
import subprocess
import time
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def run_experiment(exp_name, data_ratio, lora_rank, fusion_type, base_args):
    """
    运行单个实验配置，返回结果字典
    """
    print(f"\n{'='*60}")
    print(f"开始实验: {exp_name}")
    print(f"  数据比例: {data_ratio}, LoRA秩: {lora_rank}, 融合方式: {fusion_type}")
    print(f"{'='*60}")

    # 构建训练命令
    cmd = [
        "python", "train.py",
        "--data_dir", base_args["data_dir"],
        "--fusion_type", fusion_type,
        "--text_model", base_args["text_model"],
        "--epochs", str(base_args["epochs"]),
        "--batch_size", str(base_args["batch_size"]),
        "--grad_accum_steps", str(base_args["grad_accum_steps"]),
        "--lr", str(base_args["lr"]),
        "--lora_rank", str(lora_rank),
        "--data_ratio", str(data_ratio),
        "--output_dir", f"outputs/{exp_name}",
    ]

    start_time = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=base_args.get("timeout", 7200))
        train_time = time.time() - start_time
        print(result.stdout)
        if result.returncode != 0:
            print(f"训练失败: {result.stderr}")
            return None
    except Exception as e:
        print(f"运行异常: {e}")
        return None

    # 运行评估
    model_path = f"outputs/{exp_name}/best_model.pt"
    eval_json = f"outputs/{exp_name}/eval_results.json"

    if not os.path.exists(model_path):
        print(f"模型文件未生成: {model_path}")
        return None

    eval_cmd = [
        "python", "evaluate.py",
        "--model_path", model_path,
        "--test_csv", os.path.join(base_args["data_dir"], "test.csv"),
        "--fusion_type", fusion_type,
        "--text_model", base_args["text_model"],
        "--batch_size", str(base_args["batch_size"] * 2),
        "--lora_rank", str(lora_rank),
        "--output_json", eval_json,
    ]

    try:
        eval_result = subprocess.run(eval_cmd, capture_output=True, text=True, timeout=1200)
        print(eval_result.stdout)
    except Exception as e:
        print(f"评估异常: {e}")
        return None

    # 读取评估结果
    if os.path.exists(eval_json):
        with open(eval_json, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
    else:
        eval_data = {}

    # 获取显存信息
    gpu_mem = eval_data.get("gpu_memory_mb", 0)
    latency = eval_data.get("latency_ms_per_sample", 0)

    return {
        "exp_name": exp_name,
        "data_ratio": data_ratio,
        "lora_rank": lora_rank,
        "fusion_type": fusion_type,
        "train_time_sec": round(train_time, 2),
        "gpu_memory_mb": gpu_mem,
        "latency_ms": latency,
        "metrics": eval_data.get("metrics", {}),
    }


def plot_ablation_results(results, output_dir):
    """绘制消融实验结果图表"""
    os.makedirs(output_dir, exist_ok=True)

    df = pd.DataFrame(results)

    # 1. 早期融合 vs 晚期融合对比
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    fusion_types = ["early", "late"]
    colors = {"early": "#e74c3c", "late": "#3498db"}
    metrics_to_plot = ["AUC", "F1", "Accuracy", "Precision", "Recall"]

    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx // 3, idx % 3]
        for ft in fusion_types:
            subset = df[df["fusion_type"] == ft]
            if not subset.empty and "macro_avg" in subset["metrics"].iloc[0]:
                values = [m.get("macro_avg", {}).get(metric, 0) for m in subset["metrics"]]
                labels = [f"{r['data_ratio']*100:.0f}%\nr={r['lora_rank']}" for _, r in subset.iterrows()]
                ax.plot(range(len(values)), values, "-o", label=ft, color=colors[ft])
                ax.set_xticks(range(len(values)))
                ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_title(f"Macro {metric}")
        ax.set_ylabel(metric)
        ax.legend()
        ax.grid(True, alpha=0.3)

    # 效率对比
    ax = axes[1, 2]
    for ft in fusion_types:
        subset = df[df["fusion_type"] == ft]
        if not subset.empty:
            ax.scatter(subset["train_time_sec"], subset["latency_ms"], label=ft, color=colors[ft], s=100)
    ax.set_xlabel("Train Time (s)")
    ax.set_ylabel("Latency (ms/sample)")
    ax.set_title("Efficiency Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ablation_fusion_comparison.png"), dpi=150)
    plt.close()

    # 2. 数据比例消融图
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for idx, metric in enumerate(["AUC", "F1", "Accuracy"]):
        ax = axes[idx]
        for ft in fusion_types:
            subset = df[df["fusion_type"] == ft].sort_values("data_ratio")
            if not subset.empty:
                values = [m.get("macro_avg", {}).get(metric, 0) for m in subset["metrics"]]
                ratios = subset["data_ratio"].tolist()
                ax.plot(ratios, values, "-o", label=ft, color=colors[ft])
        ax.set_xlabel("Data Ratio")
        ax.set_ylabel(metric)
        ax.set_title(f"Data Ratio Ablation - {metric}")
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ablation_data_ratio.png"), dpi=150)
    plt.close()

    # 3. LoRA秩消融图
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for idx, metric in enumerate(["AUC", "F1", "Accuracy"]):
        ax = axes[idx]
        for ft in fusion_types:
            subset = df[df["fusion_type"] == ft].sort_values("lora_rank")
            if not subset.empty:
                values = [m.get("macro_avg", {}).get(metric, 0) for m in subset["metrics"]]
                ranks = subset["lora_rank"].tolist()
                ax.plot(ranks, values, "-o", label=ft, color=colors[ft])
        ax.set_xlabel("LoRA Rank")
        ax.set_ylabel(metric)
        ax.set_title(f"LoRA Rank Ablation - {metric}")
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ablation_lora_rank.png"), dpi=150)
    plt.close()

    print(f"图表已保存至: {output_dir}")


def main(args):
    base_args = {
        "data_dir": args.data_dir,
        "text_model": args.text_model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "lr": args.lr,
        "timeout": args.timeout,
    }

    all_results = []

    # 实验1: 数据比例消融 (固定lora_rank=16, late fusion)
    if args.run_data_ratio:
        for ratio in [0.1, 0.25, 0.5, 1.0]:
            exp_name = f"late_ratio{int(ratio*100)}_r16"
            result = run_experiment(exp_name, ratio, 16, "late", base_args)
            if result:
                all_results.append(result)
                # 保存中间结果
                with open("outputs/ablation_results.json", "w", encoding="utf-8") as f:
                    json.dump(all_results, f, ensure_ascii=False, indent=2)

    # 实验2: LoRA秩消融 (固定data_ratio=1.0, late fusion)
    if args.run_lora_rank:
        for rank in [8, 16, 32]:
            exp_name = f"late_ratio100_r{rank}"
            result = run_experiment(exp_name, 1.0, rank, "late", base_args)
            if result:
                all_results.append(result)
                with open("outputs/ablation_results.json", "w", encoding="utf-8") as f:
                    json.dump(all_results, f, ensure_ascii=False, indent=2)

    # 实验3: 早期融合 vs 晚期融合 (固定data_ratio=1.0, lora_rank=16)
    if args.run_fusion_compare:
        for fusion in ["early", "late"]:
            exp_name = f"{fusion}_ratio100_r16"
            result = run_experiment(exp_name, 1.0, 16, fusion, base_args)
            if result:
                all_results.append(result)
                with open("outputs/ablation_results.json", "w", encoding="utf-8") as f:
                    json.dump(all_results, f, ensure_ascii=False, indent=2)

    # 绘制图表
    if all_results:
        plot_ablation_results(all_results, "outputs/ablation_plots")

    print("\n所有实验完成！")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--text_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--timeout", type=int, default=7200, help="单个实验超时时间(秒)")
    parser.add_argument("--run_data_ratio", action="store_true", default=True, help="运行数据比例消融")
    parser.add_argument("--run_lora_rank", action="store_true", default=True, help="运行LoRA秩消融")
    parser.add_argument("--run_fusion_compare", action="store_true", default=True, help="运行融合方式对比")
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)
    main(args)
