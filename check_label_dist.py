import pandas as pd

df = pd.read_csv(r"d:\毕业论文\data\train.csv")
print("列名:", df.columns.tolist())
print()

# 用实际存在的标签列
label_cols = [c for c in df.columns if c in ["atelectasis", "cardiomegaly", "effusion", "infiltration", "nodule", "pneumonia", "pneumothorax", "edema", "no_finding"]]
print(f"可用标签列: {label_cols}")
print()

print(f"训练集总样本数: {len(df)}")
print("\n各标签正样本数及占比:")
for col in label_cols:
    if col == "no_finding":
        continue
    pos = df[col].sum()
    ratio = pos / len(df) * 100
    print(f"  {col:<15} {int(pos):>5}  ({ratio:.2f}%)")

# 正常样本数（所有疾病标签都为0）
disease_cols = [c for c in label_cols if c != "no_finding"]
if disease_cols:
    no_finding = (df[disease_cols].sum(axis=1) == 0).sum()
    print(f"\n  {'no_finding(计算)':<15} {int(no_finding):>5}  ({no_finding/len(df)*100:.2f}%)")

# 验证集
val_df = pd.read_csv(r"d:\毕业论文\data\val.csv")
print(f"\n验证集总样本数: {len(val_df)}")
for col in disease_cols:
    pos = val_df[col].sum()
    ratio = pos / len(val_df) * 100
    print(f"  {col:<15} {int(pos):>5}  ({ratio:.2f}%)")
no_finding_val = (val_df[disease_cols].sum(axis=1) == 0).sum()
print(f"  {'no_finding(计算)':<15} {int(no_finding_val):>5}  ({no_finding_val/len(val_df)*100:.2f}%)")
