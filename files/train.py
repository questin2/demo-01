"""
训练脚本（增强版）：
- 支持数据比例采样（消融实验用）
- 余弦退火 + Warmup学习率调度
- 完整的验证指标（AUC/F1/Accuracy/Precision/Recall）
- 训练曲线自动保存
- WandB实验跟踪（可选）

用法示例：
  python train.py --fusion_type late --epochs 10 --batch_size 4 --grad_accum_steps 4
  python train.py --fusion_type early --data_ratio 0.5 --lora_rank 16
"""

import os
import argparse
import time
import torch
from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
import numpy as np

from dataset import CXRMultimodalDataset, LABEL_COLS
from models import VisionEncoder, build_text_backbone, LateFusionModel, EarlyFusionModel
from utils import WarmupCosineScheduler, TrainingLogger, get_gpu_memory_info, format_time, save_model_with_config
from evaluate import compute_metrics


def evaluate_full(model, loader, device, fusion_type):
    """完整评估：返回所有指标字典"""
    model.eval()
    all_logits, all_labels = [], []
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

    all_logits = np.concatenate(all_logits, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    metrics = compute_metrics(all_labels, all_logits, threshold=0.5)

    # 打印逐类AUC
    for name, vals in metrics["per_class"].items():
        print(f"  {name}: AUC={vals['AUC']:.4f} F1={vals['F1']:.4f}")
    print(f"  Macro AUC: {metrics['macro_avg'].get('AUC', 0):.4f}")
    print(f"  Macro F1:  {metrics['macro_avg'].get('F1', 0):.4f}")

    return metrics


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 初始化WandB（如果可用）
    wandb = None
    if args.use_wandb:
        try:
            import wandb as wb
            wb.init(project="chest-xray-multimodal", config=vars(args))
            wandb = wb
            print("WandB已启用")
        except ImportError:
            print("WandB未安装，跳过实验跟踪")

    vision_encoder = VisionEncoder().to(device)
    text_backbone, tokenizer = build_text_backbone(
        model_name=args.text_model, use_4bit=True, lora_rank=args.lora_rank
    )
    text_hidden_dim = text_backbone.config.hidden_size

    if args.fusion_type == "late":
        model = LateFusionModel(vision_encoder, text_backbone, text_hidden_dim).to(device)
    else:
        model = EarlyFusionModel(vision_encoder, text_backbone, text_hidden_dim).to(device)

    # 数据加载
    full_train_dataset = CXRMultimodalDataset(f"{args.data_dir}/train.csv", tokenizer, train=True)
    val_dataset = CXRMultimodalDataset(f"{args.data_dir}/val.csv", tokenizer, train=False)

    # 数据比例消融：采样子集
    if args.data_ratio < 1.0:
        num_samples = int(len(full_train_dataset) * args.data_ratio)
        indices = np.random.choice(len(full_train_dataset), num_samples, replace=False)
        train_dataset = Subset(full_train_dataset, indices)
        print(f"使用 {args.data_ratio*100:.0f}% 训练数据: {num_samples}/{len(full_train_dataset)}")
    else:
        train_dataset = full_train_dataset

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # 优化器 + 学习率调度
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))

    total_steps = len(train_loader) * args.epochs // args.grad_accum_steps
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = WarmupCosineScheduler(optimizer, warmup_steps, total_steps, min_lr_ratio=1e-6 / args.lr)

    criterion = torch.nn.BCEWithLogitsLoss()
    scaler = GradScaler()

    # 训练日志
    os.makedirs(args.output_dir, exist_ok=True)
    logger = TrainingLogger(args.output_dir)

    best_auc = 0.0
    global_step = 0

    for epoch in range(args.epochs):
        epoch_start = time.time()
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            images = batch["image"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with autocast(dtype=torch.bfloat16):
                logits = model(images, input_ids, attention_mask)
                loss = criterion(logits, labels) / args.grad_accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % args.grad_accum_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if wandb and global_step % 10 == 0:
                    wandb.log({"train/loss": loss.item() * args.grad_accum_steps, "train/lr": scheduler.get_lr()[0]}, step=global_step)

            total_loss += loss.item() * args.grad_accum_steps

            if step % 20 == 0:
                mem = get_gpu_memory_info()
                print(f"Epoch {epoch} Step {step}/{len(train_loader)} Loss: {loss.item():.4f} "
                      f"LR: {scheduler.get_lr()[0]:.2e} GPU: {mem['allocated_mb']:.0f}MB")

        avg_loss = total_loss / len(train_loader)
        epoch_time = time.time() - epoch_start

        print(f"\n=== Epoch {epoch} 完成, 平均Loss: {avg_loss:.4f}, 耗时: {format_time(epoch_time)} ===")
        print("验证集评估：")
        val_metrics = evaluate_full(model, val_loader, device, args.fusion_type)
        val_auc = val_metrics.get("macro_avg", {}).get("AUC", 0)

        # 记录日志
        logger.log_epoch(epoch, avg_loss, val_metrics, scheduler.get_lr()[0], epoch_time)

        if wandb:
            wandb.log({
                "val/macro_auc": val_metrics.get("macro_avg", {}).get("AUC", 0),
                "val/macro_f1": val_metrics.get("macro_avg", {}).get("F1", 0),
                "val/micro_f1": val_metrics.get("micro_avg", {}).get("F1", 0),
                "epoch": epoch,
            }, step=global_step)

        # 保存最佳模型
        if val_auc > best_auc:
            best_auc = val_auc
            best_path = os.path.join(args.output_dir, "best_model.pt")
            save_model_with_config(model, best_path, {
                "fusion_type": args.fusion_type,
                "lora_rank": args.lora_rank,
                "data_ratio": args.data_ratio,
                "epoch": epoch,
                "val_auc": val_auc,
            })
            print(f"保存最佳模型，Val Macro AUC={best_auc:.4f}")

    # 保存训练曲线
    logger.plot_curves(os.path.join(args.output_dir, "training_curves.png"))
    logger.save_history(os.path.join(args.output_dir, "training_history.json"))

    print(f"\n训练完成！最佳验证AUC: {best_auc:.4f}")
    print(f"结果保存至: {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--output_dir", type=str, default="outputs/late_fusion")
    parser.add_argument("--fusion_type", type=str, choices=["early", "late"], default="late")
    parser.add_argument("--text_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--data_ratio", type=float, default=1.0, help="训练数据采样比例(0-1]")
    parser.add_argument("--use_wandb", action="store_true", help="启用WandB实验跟踪")
    args = parser.parse_args()

    train(args)
