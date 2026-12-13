"""
肺炎标签质量排查脚本：
- 检查 data_prep.py 中标签映射逻辑是否有重叠
- 统计肺炎正样本中同时带有其他相近标签的比例
- 输出肺炎类别的混淆矩阵
- 生成标签重叠分析报告

运行：python files/check_pneumonia_labels.py --metadata_csv data/metadata.csv --output_dir outputs/pneumonia_label_check
"""

import os
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import json

# 与 data_prep.py 保持一致的关键词映射
PROBLEM_KEYWORDS = {
    "cardiomegaly": [
        "Cardiomegaly", "cardiomegaly", "enlarged heart", "cardiac silhouette enlarged",
        "Cardiomegaly/borderline", "Borderline cardiomegaly",
    ],
    "effusion": [
        "Pleural Effusion", "pleural effusion", "pleural fluid",
        "Effusion", "effusion",
    ],
    "pneumonia": [
        "Pneumonia", "pneumonia", "Consolidation", "consolidation",
        "Infiltrate", "infiltrate", "Opacity", "opacity",
        "Lobar pneumonia", "Bronchopneumonia",
    ],
    "pneumothorax": [
        "Pneumothorax", "pneumothorax", "collapsed lung",
    ],
    "nodule": [
        "Nodule", "nodule", "Mass", "mass", "Tumor", "tumor",
        "Lung opacity", "pulmonary nodule",
    ],
    "edema": [
        "Edema", "edema", "Pulmonary edema", "fluid overload",
        "Congestive heart failure", "CHF",
    ],
    "atelectasis": [
        "Atelectasis", "atelectasis", "Collapse", "collapse",
        "Atelectatic changes",
    ],
}


def analyze_label_overlap(df):
    """分析标签重叠情况"""
    label_cols = list(PROBLEM_KEYWORDS.keys()) + ["no_finding"]
    results = {}

    # 1. 每个类别的正样本数
    print("\n【1. 各类别正样本数量】")
    counts = df[label_cols].sum()
    for col in label_cols:
        print(f"  {col:<15}: {counts[col]}")

    # 2. 多标签共现矩阵
    print("\n【2. 疾病类别共现矩阵】")
    disease_cols = [c for c in label_cols if c != "no_finding"]
    cooccurrence = df[disease_cols].corrwith(df[disease_cols]) if False else None

    # 手动计算共现
    cooccur_matrix = {}
    for i, col_a in enumerate(disease_cols):
        for j, col_b in enumerate(disease_cols):
            if i < j:
                both = ((df[col_a] == 1) & (df[col_b] == 1)).sum()
                total = len(df)
                cooccur_matrix[f"{col_a}_x_{col_b}"] = {
                    "count": int(both),
                    "percentage_of_total": round(both / total * 100, 2),
                    "conditional_a_given_b": round(both / max(df[col_b].sum(), 1) * 100, 2),
                    "conditional_b_given_a": round(both / max(df[col_a].sum(), 1) * 100, 2),
                }

    # 3. 肺炎相关分析
    print("\n【3. 肺炎(Pneumonia)标签深度分析】")
    pneumonia_positive = df[df["pneumonia"] == 1]
    pneumonia_negative = df[df["pneumonia"] == 0]

    print(f"  肺炎正样本数: {len(pneumonia_positive)} ({len(pneumonia_positive)/len(df)*100:.1f}%)")
    print(f"  肺炎负样本数: {len(pneumonia_negative)} ({len(pneumonia_negative)/len(df)*100:.1f}%)")

    # 肺炎正样本中其他标签的分布
    print("\n  肺炎正样本中其他标签的共现比例:")
    for col in disease_cols:
        if col == "pneumonia":
            continue
        both_count = ((pneumonia_positive[col] == 1)).sum()
        pct = both_count / len(pneumonia_positive) * 100
        print(f"    {col:<15}: {both_count}/{len(pneumonia_positive)} = {pct:.1f}%")

    # 4. 关键字重叠检测
    print("\n【4. 关键字重叠检测】")
    # 检查哪些关键字可能跨类别匹配
    keyword_overlap = []
    for label_a, keywords_a in PROBLEM_KEYWORDS.items():
        for label_b, keywords_b in PROBLEM_KEYWORDS.items():
            if label_a >= label_b:
                continue
            for ka in keywords_a:
                for kb in keywords_b:
                    # 检查是否一个关键字是另一个的子串
                    if ka.lower() in kb.lower() or kb.lower() in ka.lower():
                        keyword_overlap.append({
                            "label_a": label_a,
                            "keyword_a": ka,
                            "label_b": label_b,
                            "keyword_b": kb,
                            "overlap_type": "substring" if ka.lower() != kb.lower() else "identical",
                        })

    if keyword_overlap:
        print(f"  发现 {len(keyword_overlap)} 组关键字重叠:")
        for item in keyword_overlap:
            print(f"    {item['label_a']}('{item['keyword_a']}') <-> "
                  f"{item['label_b']}('{item['keyword_b']}') "
                  f"[{item['overlap_type']}]")
    else:
        print("  未发现明显的关键字重叠")

    # 5. 潜在问题样本
    print("\n【5. 潜在标签噪声样本检测】")
    # 同时标记为肺炎和其他相近类别的样本
    suspicious = df[
        (df["pneumonia"] == 1) &
        ((df["atelectasis"] == 1) | (df["effusion"] == 1) | (df["nodule"] == 1))
    ]
    print(f"  肺炎+其他相近标签的样本数: {len(suspicious)}")
    print(f"  占肺炎正样本比例: {len(suspicious)/max(len(pneumonia_positive),1)*100:.1f}%")

    # 6. 保存结果
    output = {
        "label_counts": {k: int(v) for k, v in counts.items()},
        "cooccurrence": cooccur_matrix,
        "pneumonia_analysis": {
            "positive_count": int(len(pneumonia_positive)),
            "negative_count": int(len(pneumonia_negative)),
            "other_label_cooccurrence": {
                col: int(((pneumonia_positive[col] == 1)).sum())
                for col in disease_cols if col != "pneumonia"
            },
        },
        "suspicious_samples": int(len(suspicious)),
        "keyword_overlaps": keyword_overlap,
    }

    return output


def plot_confusion_matrix(y_true, y_pred, labels, save_path):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix - Pneumonia vs Other Classes", fontsize=14)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    # 设置刻度标签
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([l[:12] for l in labels], rotation=45, ha="right")
    ax.set_yticklabels([l[:12] for l in labels])

    # 添加数值
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8)

    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"混淆矩阵已保存至: {save_path}")


def main(args):
    print(f"读取数据: {args.metadata_csv}")
    df = pd.read_csv(args.metadata_csv)
    print(f"总样本数: {len(df)}")

    # 分析标签重叠
    results = analyze_label_overlap(df)

    # 保存 JSON 结果
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "pneumonia_label_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n分析结果已保存至: {output_dir}/pneumonia_label_analysis.json")

    # 如果有预测结果，绘制混淆矩阵
    if args.predictions_json and os.path.exists(args.predictions_json):
        with open(args.predictions_json, "r") as f:
            pred_data = json.load(f)

        probs = np.array(pred_data["probs"])
        labels = np.array(pred_data["labels"])

        # 使用默认阈值
        y_pred = (probs >= 0.5).astype(int)

        # 肺炎类别的混淆矩阵（二分类）
        pneumonia_true = labels[:, 2]  # pneumonia 在 LABEL_COLS 中的索引
        pneumonia_pred = y_pred[:, 2]

        labels_bin = ["No Pneumonia", "Pneumonia"]
        plot_confusion_matrix(pneumonia_true, pneumonia_pred, labels_bin,
                              os.path.join(output_dir, "pneumonia_confusion_matrix.png"))

    print("\n分析完成！")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata_csv", type=str, default="data/metadata.csv")
    parser.add_argument("--output_dir", type=str, default="outputs/pneumonia_label_check")
    parser.add_argument("--predictions_json", type=str, default="", help="可选：预测概率JSON路径")
    args = parser.parse_args()

    main(args)
