"""
完整评估脚本：
- 计算每类 AUC、F1、Accuracy、Precision、Recall
- 输出宏平均和微平均
- 支持保存结果到JSON
"""

import os
import json
import argparse
import time
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score, precision_score, recall_score,
    classification_report, confusion_matrix
)

from dataset import CXRMultimodalDataset, LABEL_COLS
from models import VisionEncoder, build_text_backbone, LateFusionModel, EarlyFusionModel


def compute_metrics(y_true, y_pred_probs, threshold=0.5):
    """
    计算多标签分类的完整指标
    Args:
        y_true: (N, C) 真实标签
        y_pred_probs: (N, C) 预测概率
    Returns:
        dict: 各类别和平均指标
    """
    y_pred = (y_pred_probs >= threshold).astype(int)
    num_classes = len(LABEL_COLS)

    results = {
        "per_class": {},
        "macro_avg": {},
        "micro_avg": {},
    }

    # 逐类计算
    aucs = []
    for i, name in enumerate(LABEL_COLS):
        yt = y_true[:, i]
        yp_prob = y_pred_probs[:, i]
        yp = y_pred[:, i]

        # 跳过单类别情况
        if len(np.unique(yt)) < 2:
            continue

        auc = roc_auc_score(yt, yp_prob)
        f1 = f1_score(yt, yp, zero_division=0)
        acc = accuracy_score(yt, yp)
        prec = precision_score(yt, yp, zero_division=0)
        rec = recall_score(yt, yp, zero_division=0)

        results["per_class"][name] = {
            "AUC": round(float(auc), 4),
            "F1": round(float(f1), 4),
            "Accuracy": round(float(acc), 4),
            "Precision": round(float(prec), 4),
            "Recall": round(float(rec), 4),
        }
        aucs.append(auc)

    # 宏平均
    if results["per_class"]:
        for metric in ["AUC", "F1", "Accuracy", "Precision", "Recall"]:
            values = [v[metric] for v in results["per_class"].values()]
            results["macro_avg"][metric] = round(float(np.mean(values)), 4)

    # 微平均（将所有标签展平后计算）
    yt_flat = y_true.flatten()
    yp_flat = y_pred.flatten()
    results["micro_avg"]["F1"] = round(float(f1_score(yt_flat, yp_flat, zero_division=0)), 4)
    results["micro_avg"]["Accuracy"] = round(float(accuracy_score(yt_flat, yp_flat)), 4)
    results["micro_avg"]["Precision"] = round(float(precision_score(yt_flat, yp_flat, zero_division=0)), 4)
    results["micro_avg"]["Recall"] = round(float(recall_score(yt_flat, yp_flat, zero_division=0)), 4)

    return results


def evaluate_model(model, loader, device, fusion_type):
    """评估模型，返回预测概率和真实标签"""
    model.eval()
    all_logits, all_labels = [], []

    start_time = time.time()
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].cpu().numpy()

            logits = model(images, input_ids, attention_mask)
            probs = torch.sigmoid(logits).cpu().numpy()

            all_logits.append(probs)
            all_labels.append(labels)

    elapsed = time.time() - start_time
    all_logits = np.concatenate(all_logits, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # 计算推理延迟（ms/sample）
    num_samples = len(all_labels)
    latency_ms = (elapsed / num_samples) * 1000

    return all_logits, all_labels, latency_ms


def get_gpu_memory_mb():
    """获取当前GPU显存占用（MB）"""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 / 1024
    return 0.0


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    vision_encoder = VisionEncoder().to(device)
    text_backbone, tokenizer = build_text_backbone(
        args.text_model, use_4bit=True, lora_rank=args.lora_rank
    )
    text_hidden_dim = text_backbone.config.hidden_size

    if args.fusion_type == "late":
        model = LateFusionModel(vision_encoder, text_backbone, text_hidden_dim).to(device)
    else:
        model = EarlyFusionModel(vision_encoder, text_backbone, text_hidden_dim).to(device)

    if args.model_path and os.path.exists(args.model_path):
        checkpoint = torch.load(args.model_path, map_location=device)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
        model.load_state_dict(state_dict, strict=False)
        print(f"加载模型权重: {args.model_path}")
    else:
        print("警告：未提供模型权重路径或路径不存在，使用随机初始化评估")

    test_dataset = CXRMultimodalDataset(args.test_csv, tokenizer, train=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    print(f"测试集样本数: {len(test_dataset)}")

    # 评估
    probs, labels, latency = evaluate_model(model, test_loader, device, args.fusion_type)
    metrics = compute_metrics(labels, probs, threshold=0.5)

    # 显存占用
    gpu_mem = get_gpu_memory_mb()

    # 打印结果
    print("\n" + "=" * 60)
    print(f"评估结果 - {args.fusion_type.upper()} FUSION")
    print("=" * 60)

    print("\n【逐类指标】")
    for name, vals in metrics["per_class"].items():
        print(f"  {name:15s} AUC={vals['AUC']:.4f}  F1={vals['F1']:.4f}  "
              f"Acc={vals['Accuracy']:.4f}  Prec={vals['Precision']:.4f}  Rec={vals['Recall']:.4f}")

    print("\n【宏平均 Macro Average】")
    for k, v in metrics["macro_avg"].items():
        print(f"  {k}: {v:.4f}")

    print("\n【微平均 Micro Average】")
    for k, v in metrics["micro_avg"].items():
        print(f"  {k}: {v:.4f}")

    print(f"\n【效率指标】")
    print(f"  推理延迟: {latency:.2f} ms/sample")
    print(f"  GPU显存占用: {gpu_mem:.2f} MB")

    # 保存结果
    if args.output_json:
        result_dict = {
            "fusion_type": args.fusion_type,
            "model_path": args.model_path,
            "num_samples": len(labels),
            "metrics": metrics,
            "latency_ms_per_sample": round(latency, 2),
            "gpu_memory_mb": round(gpu_mem, 2),
        }
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(result_dict, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存至: {args.output_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--test_csv", type=str, default="data/test.csv")
    parser.add_argument("--fusion_type", type=str, choices=["early", "late"], default="late")
    parser.add_argument("--text_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--output_json", type=str, default="outputs/eval_results.json")
    args = parser.parse_args()

    main(args)
