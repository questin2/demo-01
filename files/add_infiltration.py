"""从现有数据集的报告文本中提取 infiltration 标签"""
import pandas as pd
import os

INFILTRATION_KEYWORDS = [
    "Infiltrate", "infiltrate", "infiltration", "Infiltration",
    "Pulmonary infiltrate", "ground-glass opacity",
]

def has_infiltration(text):
    if pd.isna(text) or not text:
        return 0
    text = str(text).lower()
    for kw in INFILTRATION_KEYWORDS:
        if kw.lower() in text:
            return 1
    return 0

def add_infiltration_column(input_csv, output_csv):
    df = pd.read_csv(input_csv)
    
    df["infiltration"] = df["report_text"].apply(has_infiltration)
    
    cols = ['image_path', 'uid', 'projection', 'findings', 'impression', 'report_text',
            'cardiomegaly', 'effusion', 'pneumonia', 'infiltration', 'pneumothorax', 
            'nodule', 'edema', 'atelectasis', 'no_finding']
    
    df = df[cols]
    
    df.to_csv(output_csv, index=False)
    print(f"已更新: {output_csv}, infiltration 阳性数: {df['infiltration'].sum()}")

for fname in ["metadata.csv", "train.csv", "val.csv", "test.csv"]:
    input_path = os.path.join("data", fname)
    output_path = os.path.join("data", fname)
    add_infiltration_column(input_path, output_path)

print("\n完整标签分布：")
df = pd.read_csv("data/metadata.csv")
print(df[['cardiomegaly', 'effusion', 'pneumonia', 'infiltration', 'pneumothorax', 
          'nodule', 'edema', 'atelectasis', 'no_finding']].sum())