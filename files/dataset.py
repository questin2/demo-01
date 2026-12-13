"""
多模态数据集加载：图像 + 报告文本 + 弱标签
支持正常/强增强两种模式
"""

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


LABEL_COLS = [
    "cardiomegaly", "effusion", "pneumonia", "infiltration",
    "pneumothorax", "nodule", "edema", "atelectasis", "no_finding",
]


def get_image_transform(image_size=224, train=True, augmentation="normal"):
    """
    获取图像变换

    Args:
        image_size: 目标尺寸
        train: 是否训练模式
        augmentation: "normal" 或 "strong"
    """
    if train:
        if augmentation == "strong":
            transform_list = [
                transforms.Resize((int(image_size * 1.125), int(image_size * 1.125))),
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
                transforms.RandomHorizontalFlip(p=0.3),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                     std=[0.26862954, 0.26130258, 0.27577711]),
            ]
        else:
            transform_list = [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.3),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                     std=[0.26862954, 0.26130258, 0.27577711]),
            ]
        return transforms.Compose(transform_list)

    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                             std=[0.26862954, 0.26130258, 0.27577711]),
    ])


class CXRMultimodalDataset(Dataset):
    def __init__(self, csv_path, tokenizer, image_size=224, max_length=192, train=True, augmentation="normal"):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.transform = get_image_transform(image_size, train=train, augmentation=augmentation)
        self.max_length = max_length
        self.augmentation = augmentation

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image = Image.open(row["image_path"]).convert("RGB")
        image = self.transform(image)

        text = str(row["report_text"])[:2000]
        tokenized = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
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
