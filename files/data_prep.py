"""
解析 Indiana University Chest X-Ray 数据集：
- 输入：indiana_reports.csv（报告+诊断标签） + indiana_projections.csv（图像文件名）
         + images_normalized/ 文件夹（PNG 图像）
- 输出：metadata.csv，每行是一张图像 + 对应的 findings/impression 文本 + 弱标签
- train.csv / val.csv / test.csv 划分

标签来源：indiana_reports.csv 的 Problems 列（医学主题词，分号分隔）
映射到论文需要的 8 个类别：cardiomegaly, effusion, pneumonia, pneumothorax,
nodule, edema, atelectasis, no_finding。
"""

import os
import re
import argparse
import pandas as pd
from pathlib import Path

# Indiana Problems 关键词 -> 标签名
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
        "Opacity", "opacity",
        "Lobar pneumonia", "Bronchopneumonia",
    ],
    "infiltration": [
        "Infiltrate", "infiltrate", "infiltration", "Infiltration",
        "Pulmonary infiltrate", "ground-glass opacity",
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

LABEL_COLS = list(PROBLEM_KEYWORDS.keys()) + ["no_finding"]


def map_indiana_labels(problems_str):
    """从 Indiana Problems 列生成 8 类弱标签"""
    if pd.isna(problems_str) or str(problems_str).strip() == "" or str(problems_str) == "None available":
        return {col: 0 for col in LABEL_COLS} | {"no_finding": 1}

    problems = str(problems_str)
    labels = {col: 0 for col in PROBLEM_KEYWORDS}
    matched_any = False

    for label, keywords in PROBLEM_KEYWORDS.items():
        for kw in keywords:
            if kw.lower() in problems.lower():
                labels[label] = 1
                matched_any = True
                break

    labels["no_finding"] = 0 if matched_any else 1
    return labels


def build_metadata(reports_csv, projections_csv, images_dir, output_csv):
    print(f"读取报告: {reports_csv}")
    reports = pd.read_csv(reports_csv)
    print(f"读取投影: {projections_csv}")
    projections = pd.read_csv(projections_csv)
    print(f"报告行数: {len(reports)}, 投影行数: {len(projections)}")

    # 合并：一个 uid 可能对应多张图像（PA + Lateral）
    merged = reports.merge(projections, on="uid", how="inner")
    print(f"合并后样本数: {len(merged)}")

    rows = []
    for _, row in merged.iterrows():
        uid = int(row["uid"])
        filename = row["filename"]
        image_path = os.path.join(images_dir, filename)

        if not os.path.exists(image_path):
            continue

        findings = str(row.get("findings", "") or "")
        impression = str(row.get("impression", "") or "")
        combined_text = f"{findings} {impression}".strip()

        if not combined_text or combined_text.lower() == "none available":
            continue

        labels = map_indiana_labels(row.get("Problems", ""))

        entry = {
            "image_path": image_path,
            "uid": uid,
            "projection": row.get("projection", ""),
            "findings": findings,
            "impression": impression,
            "report_text": combined_text,
            **labels,
        }
        rows.append(entry)

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"\n生成 {len(df)} 条 图像-文本 样本，已保存至 {output_csv}")

    if len(df) > 0:
        print("标签分布：")
        print(df[LABEL_COLS].sum())
    else:
        print("警告：没有生成任何样本，请检查路径。")

    return df


def split_dataset(df, output_dir, seed=42, train_ratio=0.7, val_ratio=0.15):
    """按 uid 划分，避免同一患者出现在多个集合中"""
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    unique_uids = df["uid"].unique()
    n = len(unique_uids)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_uids = set(unique_uids[:train_end])
    val_uids = set(unique_uids[train_end:val_end])
    test_uids = set(unique_uids[val_end:])

    train_df = df[df["uid"].isin(train_uids)].reset_index(drop=True)
    val_df = df[df["uid"].isin(val_uids)].reset_index(drop=True)
    test_df = df[df["uid"].isin(test_uids)].reset_index(drop=True)

    for name, subset in [("train", train_df), ("val", val_df), ("test", test_df)]:
        path = os.path.join(output_dir, f"{name}.csv")
        subset.to_csv(path, index=False)
        print(f"  {name}: {len(subset)} 条 (uid: {subset['uid'].nunique()})")

    print(f"划分完成 - train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="解析 Indiana 胸部X光数据集")
    parser.add_argument("--reports_csv", type=str, default="data/indiana_reports.csv")
    parser.add_argument("--projections_csv", type=str, default="data/indiana_projections.csv")
    parser.add_argument("--images_dir", type=str, default="data/images_normalized")
    parser.add_argument("--output_dir", type=str, default="data")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    metadata_csv = os.path.join(args.output_dir, "metadata.csv")

    df = build_metadata(args.reports_csv, args.projections_csv, args.images_dir, metadata_csv)
    split_dataset(df, args.output_dir)
