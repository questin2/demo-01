"""
阈值搜索与对比评估：
- 在验证集上对每个类别独立搜索最优阈值（F1最大）
- 用搜索到的阈值在测试集上重新评估，与默认0.5阈值对比
"""

import os
import json
import argparse
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, accuracy_score

from dataset import CXRMultimodalDataset, LABEL_COLS
from models import VisionEncoder, build_text_backbone, LateFusionModel, EarlyFusionModel


def get_predictions(model, loader, device):
    """获取模型在所有样本上的预测概率和真实标签"""
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].cpu().numpy()

            logits = model(images, input_ids, attention_mask)
            probs = torch.sigmoid(logits).cpu().numpy()

            all_probs.append(probs)
            all_labels.append(labels)

    return np.concatenate(all_probs, axis=0), np.concatenate(all_labels, axis=0)


def compute_metrics_with_threshold(y_true, y_pred_probs, threshold):
    """使用指定阈值计算多标签指标"""
    y_pred = (y_pred_probs >= threshold).astype(int)
    results = {"per_class": {}, "macro_avg": {}, "micro_avg": {}}

    for i, name in enumerate(LABEL_COLS):
        yt = y_true[:, i]
        yp_prob = y_pred_probs[:, i]
        yp = y_pred[:, i]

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

    # Macro average
    if results["per_class"]:
        for metric in ["AUC", "F1", "Accuracy", "Precision", "Recall"]:
            values = [v[metric] for v in results["per_class"].values()]
            results["macro_avg"][metric] = round(float(np.mean(values)), 4)

    # Micro average
    yt_flat = y_true.flatten()
    yp_flat = (y_pred_probs >= 0.5).astype(int).flatten()
    results["micro_avg"]["F1"] = round(float(f1_score(yt_flat, yp_flat, zero_division=0)), 4)
    results["micro_avg"]["Accuracy"] = round(float(accuracy_score(yt_flat, yp_flat)), 4)
    results["micro_avg"]["Precision"] = round(float(precision_score(yt_flat, yp_flat, zero_division=0)), 4)
    results["micro_avg"]["Recall"] = round(float(recall_score(yt_flat, yp_flat, zero_division=0)), 4)

    return results


def search_best_thresholds(y_true, y_pred_probs, label_names=None):
    """
    对每个类别独立搜索使F1最大的阈值
    网格搜索范围 0.01~0.99，步长0.01
    """
    if label_names is None:
        label_names = LABEL_COLS

    best_thresholds = {}
    print("\n" + "=" * 70)
    print("逐类别最优阈值搜索（验证集，F1最大）")
    print("=" * 70)
    print(f"{'类别':<15} {'最优阈值':>10} {'F1@opt':>10} {'F1@0.5':>10} {'提升幅度':>10}")
    print("-" * 70)

    for i, name in enumerate(label_names):
        yt = y_true[:, i]
        yp_prob = y_pred_probs[:, i]

        if len(np.unique(yt)) < 2:
            print(f"{name:<15} {'N/A':>10} {'-':>10} {'-':>10} {'-':>10}")
            best_thresholds[name] = 0.5
            continue

        best_f1 = -1
        best_thresh = 0.5

        for t in np.arange(0.01, 1.0, 0.01):
            yp = (yp_prob >= t).astype(int)
            f1 = f1_score(yt, yp, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = t

        f1_at_05 = f1_score(yt, (yp_prob >= 0.5).astype(int), zero_division=0)
        improvement = best_f1 - f1_at_05

        best_thresholds[name] = best_thresh

        print(f"{name:<15} {best_thresh:>10.2f} {best_f1:>10.4f} {f1_at_05:>10.4f} {improvement:>+10.4f}")

    print("=" * 70)
    return best_thresholds


def evaluate_with_thresholds(y_true, y_pred_probs, thresholds):
    """使用每类独立阈值计算指标"""
    y_pred = np.zeros_like(y_pred_probs, dtype=int)
    for i, name in enumerate(LABEL_COLS):
        y_pred[:, i] = (y_pred_probs[:, i] >= thresholds[name]).astype(int)

    results = {"per_class": {}, "macro_avg": {}, "micro_avg": {}}

    for i, name in enumerate(LABEL_COLS):
        yt = y_true[:, i]
        yp_prob = y_pred_probs[:, i]
        yp = y_pred[:, i]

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

    if results["per_class"]:
        for metric in ["AUC", "F1", "Accuracy", "Precision", "Recall"]:
            values = [v[metric] for v in results["per_class"].values()]
            results["macro_avg"][metric] = round(float(np.mean(values)), 4)

    yt_flat = y_true.flatten()
    yp_flat = y_pred.flatten()
    results["micro_avg"]["F1"] = round(float(f1_score(yt_flat, yp_flat, zero_division=0)), 4)
    results["micro_avg"]["Accuracy"] = round(float(accuracy_score(yt_flat, yp_flat)), 4)
    results["micro_avg"]["Precision"] = round(float(precision_score(yt_flat, yp_flat, zero_division=0)), 4)
    results["micro_avg"]["Recall"] = round(float(recall_score(yt_flat, yp_flat, zero_division=0)), 4)

    return results


def print_comparison(results_before, results_after, thresholds):
    """打印优化前后对比表"""
    print("\n" + "=" * 90)
    print("阈值优化效果对比（测试集）")
    print("=" * 90)
    print(f"{'类别':<15} {'阈值':>8} {'F1前':>10} {'F1后':>10} {'提升':>10} {'Prec前':>10} {'Prec后':>10} {'Rec前':>10} {'Rec后':>10}")
    print("-" * 90)

    for name in LABEL_COLS:
        before = results_before["per_class"].get(name, {})
        after = results_after["per_class"].get(name, {})

        f1_b = before.get("F1", 0)
        f1_a = after.get("F1", 0)
        prec_b = before.get("Precision", 0)
        prec_a = after.get("Precision", 0)
        rec_b = before.get("Recall", 0)
        rec_a = after.get("Recall", 0)

        print(f"{name:<15} {thresholds[name]:>8.2f} {f1_b:>10.4f} {f1_a:>10.4f} {f1_a - f1_b:>+10.4f} "
              f"{prec_b:>10.4f} {prec_a:>10.4f} {rec_b:>10.4f} {rec_a:>10.4f}")

    print("-" * 90)
    print(f"{'Macro F1':<15} {'-':>8} {results_before['macro_avg'].get('F1', 0):>10.4f} "
          f"{results_after['macro_avg'].get('F1', 0):>10.4f} "
          f"{results_after['macro_avg'].get('F1', 0) - results_before['macro_avg'].get('F1', 0):>+10.4f}")
    print(f"{'Micro F1':<15} {'-':>8} {results_before['micro_avg'].get('F1', 0):>10.4f} "
          f"{results_after['micro_avg'].get('F1', 0):>10.4f} "
          f"{results_after['micro_avg'].get('F1', 0) - results_before['micro_avg'].get('F1', 0):>+10.4f}")
    print("=" * 90)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 加载模型
    vision_encoder = VisionEncoder().to(device)
    text_backbone, tokenizer = build_text_backbone(
        args.text_model, use_4bit=True, lora_rank=args.lora_rank
    )

    if args.fusion_type == "late":
        model = LateFusionModel(vision_encoder, text_backbone, text_backbone.config.hidden_size).to(device)
    else:
        model = EarlyFusionModel(
            vision_encoder, text_backbone, text_backbone.config.hidden_size,
            vis_token_pos=getattr(args, "vis_token_pos", "end"),
        ).to(device)

    checkpoint = torch.load(args.model_path, map_location=device)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)
    print(f"已加载模型: {args.model_path}")

    # 加载数据
    val_dataset = CXRMultimodalDataset(args.val_csv, tokenizer, train=False)
    test_dataset = CXRMultimodalDataset(args.test_csv, tokenizer, train=False)

    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    print(f"验证集样本数: {len(val_dataset)}, 测试集样本数: {len(test_dataset)}")

    # 获取预测概率
    print("\n正在提取验证集预测...")
    val_probs, val_labels = get_predictions(model, val_loader, device)
    print("正在提取测试集预测...")
    test_probs, test_labels = get_predictions(model, test_loader, device)

    # 第一步：在验证集上搜索最优阈值
    thresholds = search_best_thresholds(val_labels, val_probs)

    # 第二步：用默认0.5阈值评估测试集（基线）
    baseline_results = compute_metrics_with_threshold(test_labels, test_probs, threshold=0.5)

    # 第三步：用优化阈值评估测试集
    optimized_results = evaluate_with_thresholds(test_labels, test_probs, thresholds)

    # 第四步：打印对比
    print_comparison(baseline_results, optimized_results, thresholds)

    # 第五步：保存结果
    output = {
        "thresholds_searched_on": "validation",
        "thresholds": {k: round(v, 2) for k, v in thresholds.items()},
        "baseline_0.5_test": baseline_results,
        "optimized_threshold_test": optimized_results,
    }

    output_path = os.path.join(os.path.dirname(args.model_path), "threshold_comparison.json")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存至: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="outputs/late_fusion/best_model.pt")
    parser.add_argument("--val_csv", type=str, default="data/val.csv")
    parser.add_argument("--test_csv", type=str, default="data/test.csv")
    parser.add_argument("--fusion_type", type=str, choices=["early", "late"], default="late")
    parser.add_argument("--text_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--vis_token_pos", type=str, choices=["end", "front"], default="end")
    args = parser.parse_args()

    main(args)
