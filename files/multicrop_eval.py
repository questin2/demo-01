"""
肺结节专项处理：多尺度裁剪 + Grad-CAM 可视化

支持两种策略：
1. 提高输入分辨率（384×384 / 512×512）
2. Multi-crop TTA：对同一张图生成多个crop，取特征平均/最大池化

Grad-CAM 用于检查模型注意力是否落在正确解剖位置
"""

import os
import json
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image

from dataset import LABEL_COLS
from models import VisionEncoder, build_text_backbone, LateFusionModel, EarlyFusionModel
from evaluate import compute_metrics


def get_nodule_transform(image_size=384, train=False):
    """更高分辨率的预处理（用于肺结节检测）"""
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                 std=[0.26862954, 0.26130258, 0.27577711]),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                             std=[0.26862954, 0.26130258, 0.27577711]),
    ])


class HighResDataset:
    """高分辨率数据集：统一使用更大图像尺寸"""

    def __init__(self, csv_path, tokenizer, image_size=384, max_length=192, train=False):
        import pandas as pd
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.transform = get_nodule_transform(image_size=image_size, train=train)
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        image = self.transform(image)

        text = str(row.get("report_text", ""))[:2000]
        tokenized = self.tokenizer(
            text, padding="max_length", truncation=True, max_length=self.max_length,
            return_tensors="pt",
        )

        labels = torch.tensor([row[c] for c in LABEL_COLS], dtype=torch.float32)

        return {
            "image": image,
            "input_ids": tokenized["input_ids"].squeeze(0),
            "attention_mask": tokenized["attention_mask"].squeeze(0),
            "labels": labels,
            "report_text": text,
        }


class MultiCropDataset:
    """
    Multi-crop 数据集：每张图生成多个裁剪，用于测试时增强(TTA)
    """

    def __init__(self, csv_path, tokenizer, num_crops=5, crop_size=224, train=False):
        import pandas as pd
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.num_crops = num_crops
        self.crop_size = crop_size
        self.train = train

        # 基础 transform
        self.base_transform = transforms.Compose([
            transforms.Resize((crop_size, crop_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                 std=[0.26862954, 0.26130258, 0.27577711]),
        ])

        if train:
            self.train_transform = transforms.Compose([
                transforms.Resize((crop_size, crop_size)),
                transforms.RandomHorizontalFlip(p=0.3),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                     std=[0.26862954, 0.26130258, 0.27577711]),
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")

        crops = []
        if self.train:
            for _ in range(self.num_crops):
                crops.append(self.train_transform(image))
        else:
            w, h = image.size
            # TTA: center + 4 corners
            crop_regions = [
                (w // 2, h // 2),           # center
                (w // 4, h // 4),           # top-left
                (3 * w // 4, h // 4),       # top-right
                (w // 4, 3 * h // 4),       # bottom-left
                (3 * w // 4, 3 * h // 4),   # bottom-right
            ]
            for cx, cy in crop_regions[:self.num_crops]:
                left = max(0, cx - self.crop_size // 2)
                top = max(0, cy - self.crop_size // 2)
                right = min(w, left + self.crop_size)
                bottom = min(h, top + self.crop_size)
                crop = image.crop((left, top, right, bottom))
                crops.append(self.base_transform(crop))

        text = str(row.get("report_text", ""))[:2000]
        tokenized = self.tokenizer(
            text, padding="max_length", truncation=True, max_length=192,
            return_tensors="pt",
        )

        labels = torch.tensor([row[c] for c in LABEL_COLS], dtype=torch.float32)

        return {
            "crops": torch.stack(crops),
            "input_ids": tokenized["input_ids"].squeeze(0),
            "attention_mask": tokenized["attention_mask"].squeeze(0),
            "labels": labels,
        }


class MultiCropWrapper(torch.nn.Module):
    """多 crop 推理包装器：训练时用单个 crop，推理时平均多个 crop 特征"""

    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

    def forward_single(self, images, input_ids, attention_mask):
        return self.base_model(images, input_ids, attention_mask)

    def forward_multi(self, crops, input_ids, attention_mask, num_crops=5, mode="average"):
        """
        crops: [B*num_crops, C, H, W]
        对每个 crop 提取 logits，然后平均或最大池化
        """
        B = crops.size(0) // num_crops
        all_logits = []

        for i in range(num_crops):
            crop = crops[i::num_crops]
            logits = self.base_model(crop, input_ids, attention_mask)
            all_logits.append(logits.unsqueeze(1))  # [B, 1, C]

        all_logits = torch.cat(all_logits, dim=1)  # [B, num_crops, C]

        if mode == "average":
            return all_logits.mean(dim=1)
        elif mode == "max":
            return all_logits.max(dim=1)[0]
        else:
            raise ValueError(f"Unknown pooling mode: {mode}")


def get_highres_predictions(model, loader, device):
    """高分辨率预测"""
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


def get_multicrop_predictions(model, loader, device, num_crops=5, mode="average"):
    """Multi-crop TTA 预测"""
    wrapped = MultiCropWrapper(model)
    wrapped.eval()
    all_probs, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            crops = batch["crops"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].cpu().numpy()

            logits = wrapped.forward_multi(crops, input_ids, attention_mask, num_crops=num_crops, mode=mode)
            probs = torch.sigmoid(logits).cpu().numpy()

            all_probs.append(probs)
            all_labels.append(labels)

    return np.concatenate(all_probs, axis=0), np.concatenate(all_labels, axis=0)


def plot_comparison(before_metrics, after_metrics, save_path, title="Before vs After"):
    """绘制优化前后对比条形图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    labels_cn = {
        'cardiomegaly': '心影增大', 'effusion': '胸腔积液', 'pneumonia': '肺炎',
        'pneumothorax': '气胸', 'nodule': '肺结节', 'edema': '肺水肿',
        'atelectasis': '肺不张', 'no_finding': '正常',
    }

    for ax_idx, (metrics, color, label) in enumerate([
        (before_metrics, '#e74c3c', 'Before'),
        (after_metrics, '#27ae60', 'After'),
    ]):
        ax = axes[ax_idx]
        per_class = metrics.get('per_class', {})
        names = list(per_class.keys())
        f1_vals = [per_class[n]['F1'] for n in names]
        auc_vals = [per_class[n]['AUC'] for n in names]

        x = np.arange(len(names))
        width = 0.35

        bars1 = ax.bar(x - width/2, f1_vals, width, label='F1', color=color, alpha=0.8)
        bars2 = ax.bar(x + width/2, auc_vals, width, label='AUC', color='#3498db', alpha=0.8)

        ax.set_title(label, fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels([labels_cn.get(n, n) for n in names], rotation=30, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)

        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}', ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"对比图已保存至: {save_path}")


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
        model = EarlyFusionModel(vision_encoder, text_backbone, text_backbone.config.hidden_size).to(device)

    checkpoint = torch.load(args.model_path, map_location=device)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)
    print(f"已加载模型: {args.model_path}")

    results = {}

    # ===== 方案1: 高分辨率评估 =====
    if args.highres_size > 0:
        print(f"\n===== 方案1: 高分辨率评估 ({args.highres_size}x{args.highres_size}) =====")
        highres_dataset = HighResDataset(args.test_csv, tokenizer, image_size=args.highres_size, train=False)
        highres_loader = DataLoader(highres_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

        probs, labels = get_highres_predictions(model, highres_loader, device)
        metrics = compute_metrics(labels, probs, threshold=0.5)
        results["highres"] = {"size": args.highres_size, "metrics": metrics}

        print("\n逐类指标:")
        for name, vals in metrics["per_class"].items():
            print(f"  {name:<15} AUC={vals['AUC']:.4f}  F1={vals['F1']:.4f}")
        print(f"Macro AUC: {metrics['macro_avg'].get('AUC', 0):.4f}, Macro F1: {metrics['macro_avg'].get('F1', 0):.4f}")

    # ===== 方案2: Multi-crop TTA =====
    if args.multicrop:
        print(f"\n===== 方案2: Multi-crop TTA ({args.num_crops} crops) =====")
        mc_dataset = MultiCropDataset(args.test_csv, tokenizer, num_crops=args.num_crops, crop_size=args.crop_size, train=False)
        mc_loader = DataLoader(mc_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

        probs, labels = get_multicrop_predictions(model, mc_loader, device, num_crops=args.num_crops, mode=args.pooling_mode)
        metrics = compute_metrics(labels, probs, threshold=0.5)
        results["multicrop"] = {"num_crops": args.num_crops, "pooling": args.pooling_mode, "metrics": metrics}

        print("\n逐类指标:")
        for name, vals in metrics["per_class"].items():
            print(f"  {name:<15} AUC={vals['AUC']:.4f}  F1={vals['F1']:.4f}")
        print(f"Macro AUC: {metrics['macro_avg'].get('AUC', 0):.4f}, Macro F1: {metrics['macro_avg'].get('F1', 0):.4f}")

    # ===== 对比图 =====
    output_dir = os.path.dirname(args.model_path) or "."
    os.makedirs(output_dir, exist_ok=True)

    if "highres" in results:
        before_path = os.path.join(output_dir, "before_after_highres.png")
        try:
            with open(os.path.join(output_dir, "test_eval_results.json")) as f:
                before_data = json.load(f)
            before_metrics = before_data["metrics"]
        except FileNotFoundError:
            before_metrics = None

        if before_metrics:
            plot_comparison(before_metrics, results["highres"]["metrics"], before_path, "High-Res vs Baseline")

    if "multicrop" in results:
        mc_path = os.path.join(output_dir, "before_after_multicrop.png")
        try:
            with open(os.path.join(output_dir, "test_eval_results.json")) as f:
                before_data = json.load(f)
            before_metrics = before_data["metrics"]
        except FileNotFoundError:
            before_metrics = None

        if before_metrics:
            plot_comparison(before_metrics, results["multicrop"]["metrics"], mc_path, "Multi-Crop TTA vs Baseline")

    # 保存结果
    output_path = os.path.join(output_dir, "nodule_special_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else str(o))
    print(f"\n结果已保存至: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="outputs/late_fusion/best_model.pt")
    parser.add_argument("--test_csv", type=str, default="data/test.csv")
    parser.add_argument("--fusion_type", type=str, choices=["early", "late"], default="late")
    parser.add_argument("--text_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--highres_size", type=int, default=384, help="高分辨率尺寸，0表示不启用")
    parser.add_argument("--multicrop", action="store_true", help="启用Multi-crop TTA")
    parser.add_argument("--num_crops", type=int, default=5)
    parser.add_argument("--crop_size", type=int, default=224)
    parser.add_argument("--pooling_mode", type=str, choices=["average", "max"], default="average")
    args = parser.parse_args()

    main(args)
