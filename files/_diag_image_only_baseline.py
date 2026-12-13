"""独立验证：纯影像（BiomedCLIP 冻结特征 + 逻辑回归）能到什么水平。

目的：为"融合策略对比"提供一条不依赖任何训练脚本的影像单模态基线，
用来核对原论文中"晚期融合 0.8319"是否等价于纯图像性能。

用法（在项目根目录）：
    python files/_diag_image_only_baseline.py
"""
import json
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from models import VisionEncoder
from labels import LABEL_COLS

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                         std=[0.26862954, 0.26130258, 0.27577711]),
])


class ImgDS(Dataset):
    def __init__(self, csv):
        self.df = pd.read_csv(csv)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        p = self.df.iloc[i]["image_path"].replace("\\", "/")
        return TF(Image.open(p).convert("RGB"))


@torch.no_grad()
def extract(enc, csv, bs=8):
    df = pd.read_csv(csv)
    dl = DataLoader(ImgDS(csv), batch_size=bs, shuffle=False, num_workers=2)
    feats = []
    for i, x in enumerate(dl):
        feats.append(enc(x.to(DEV)).float().cpu().numpy())
        if i % 50 == 0:
            print(f"  {csv}: {min((i+1)*bs, len(df))}/{len(df)}", flush=True)
    return np.concatenate(feats), df


def main():
    print(f"device={DEV}")
    enc = VisionEncoder().to(DEV)
    print("提取训练集特征...")
    Xtr, dtr = extract(enc, "data/train.csv")
    print("提取验证集特征...")
    Xva, dva = extract(enc, "data/val.csv")
    print(f"特征维度: {Xtr.shape}, {Xva.shape}")

    sc = StandardScaler().fit(Xtr)
    Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)

    aucs, per = [], {}
    for c in LABEL_COLS:
        m = LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced")
        m.fit(Xtr, dtr[c].values)
        p = m.predict_proba(Xva)[:, 1]
        a = roc_auc_score(dva[c].values, p)
        per[c] = round(float(a), 4)
        aucs.append(a)
        print(f"  {c:<15} AUC={a:.4f}")

    macro = float(np.mean(aucs))
    print(f"\n纯影像 Macro AUC = {macro:.4f}")

    os.makedirs("outputs/diagnostics", exist_ok=True)
    out = {
        "method": "BiomedCLIP ViT-B/16 frozen features + per-class LogisticRegression",
        "eval_set": "val (1099 samples)",
        "macro_auc": round(macro, 4),
        "per_class": per,
        "note": "不涉及任何文本输入，用于核对融合模型的影像单模态上限",
    }
    with open("outputs/diagnostics/image_only_baseline.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("已保存 outputs/diagnostics/image_only_baseline.json")


if __name__ == "__main__":
    main()
