"""
优化版训练脚本：
- 支持目标epoch数配置（不再硬编码3个epoch）
- 余弦退火 + warmup 按总步数正确计算
- 早停机制：监控验证集 Macro F1，patience=5
- 保存每轮训练曲线（Loss/AUC/F1/LR四联图）
- 支持多种损失函数：BCE / pos_weight BCE / Focal Loss / ASL
- 支持 WeightedRandomSampler
- 支持增强数据增强选项

用法：
  python train_v2.py --epochs 10 --loss_fn focal --sampler weighted --aug strong --output_dir outputs/late_fusion_v2
  python train_v2.py --epochs 15 --loss_fn asl --lr 1e-4 --batch_size 4 --grad_accum_steps 4
"""

import os
import argparse
import time
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
import numpy as np

from dataset import CXRMultimodalDataset, LABEL_COLS, get_image_transform
from models import VisionEncoder, build_text_backbone, LateFusionModel, EarlyFusionModel
from utils import WarmupCosineScheduler, TrainingLogger, get_gpu_memory_info, format_time, save_model_with_config
from losses import get_loss_fn
from evaluate import compute_metrics


def evaluate_full(model, loader, device, fusion_type, threshold=0.5):
    """完整评估：返回所有指标字典"""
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

    probs = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    metrics = compute_metrics(labels, probs, threshold=threshold)

    print("  逐类 AUC/F1:")
    for name, vals in metrics["per_class"].items():
        print(f"    {name:<15} AUC={vals['AUC']:.4f}  F1={vals['F1']:.4f}")
    print(f"  Macro AUC: {metrics['macro_avg'].get('AUC', 0):.4f}, Macro F1: {metrics['macro_avg'].get('F1', 0):.4f}")
    return metrics


class EarlyStopper:
    """早停器：监控指定指标，patience内无改善则停止"""
    def __init__(self, patience=5, min_delta=0.001, mode="max"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode  # "max" for AUC/F1, "min" for loss
        self.counter = 0
        self.best_value = None
        self.should_stop = False

    def step(self, value):
        if self.best_value is None:
            self.best_value = value
            return False

        if self.mode == "max":
            improved = value > self.best_value + self.min_delta
        else:
            improved = value < self.best_value - self.min_delta

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


def create_weighted_sampler(dataset):
    """
    按每个样本所含最稀有正标签的逆频率加权采样
    对含稀有标签的样本赋予更高权重
    """
    import pandas as pd

    df = dataset.df
    label_cols = LABEL_COLS

    # 计算每个类别的正样本数
    class_counts = df[label_cols].sum().values.astype(float)
    # 避免除零
    class_counts = np.maximum(class_counts, 1)

    # 每个样本的权重 = 其包含的所有正标签类别中，最小计数类别的逆频率
    weights = np.ones(len(df), dtype=np.float64)
    for idx in range(len(df)):
        row = df.iloc[idx]
        positive_classes = [c for c in label_cols if row[c] > 0]
        if positive_classes:
            # 取该样本所有正标签中最稀有的那个的逆频率
            min_count = min(class_counts[label_cols.index(c)] for c in positive_classes)
            weights[idx] = 1.0 / min_count
        else:
            # 负样本权重设为原始最小权重的1/10
            weights[idx] = 0.1 * weights[weights > 0].min()

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True,
    )
    print(f"WeightedSampler: 平均权重={weights.mean():.3f}, 最大权重={weights.max():.3f}")
    return sampler


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 初始化 WandB
    wandb = None
    if args.use_wandb:
        try:
            import wandb as wb
            wb.init(project="chest-xray-multimodal-v2", config=vars(args))
            wandb = wb
        except ImportError:
            print("WandB未安装，跳过实验跟踪")

    # 构建模型
    vision_encoder = VisionEncoder().to(device)
    text_backbone, tokenizer = build_text_backbone(
        model_name=args.text_model, use_4bit=True, lora_rank=args.lora_rank
    )
    text_hidden_dim = text_backbone.config.hidden_size

    if args.fusion_type == "late":
        model = LateFusionModel(
            vision_encoder, text_backbone, text_hidden_dim,
            text_pool=getattr(args, "text_pool", "last"),
        ).to(device)
    else:
        model = EarlyFusionModel(
            vision_encoder, text_backbone, text_hidden_dim,
            vis_token_pos=getattr(args, "vis_token_pos", "end"),
        ).to(device)

    # 数据加载
    full_train_dataset = CXRMultimodalDataset(
        f"{args.data_dir}/train.csv", tokenizer, train=True, augmentation=args.augmentation
    )

    # 数据比例消融
    if args.data_ratio < 1.0:
        num_samples = int(len(full_train_dataset) * args.data_ratio)
        indices = np.random.choice(len(full_train_dataset), num_samples, replace=False)
        train_dataset = Subset(full_train_dataset, indices)
        print(f"使用 {args.data_ratio*100:.0f}% 训练数据: {num_samples}/{len(full_train_dataset)}")
    else:
        train_dataset = full_train_dataset

    val_dataset = CXRMultimodalDataset(f"{args.data_dir}/val.csv", tokenizer, train=False)

    # 采样策略
    if args.sampler == "weighted":
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=create_weighted_sampler(train_dataset),
            num_workers=args.num_workers,
            drop_last=False,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=2,
        )

    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    print(f"\n训练集: {len(train_dataset)} 样本, 验证集: {len(val_dataset)} 样本")
    print(f"Batch size: {args.batch_size}, Grad accum: {args.grad_accum_steps}")
    print(f"目标 epochs: {args.epochs}, 总步数: {len(train_loader) * args.epochs // args.grad_accum_steps}")

    # 优化器 + 学习率调度
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))

    # 关键修复：total_steps 按目标 epoch 数计算，而不是当前已训练的 epoch 数
    total_steps = len(train_loader) * args.epochs // args.grad_accum_steps
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = WarmupCosineScheduler(optimizer, warmup_steps, total_steps, min_lr_ratio=1e-6 / args.lr)

    # 损失函数
    if args.loss_fn == "pos_weight_bce":
        # 从训练集计算每类的 pos_weight = 负样本数 / 正样本数
        train_labels = torch.tensor(
            [train_dataset[i]["labels"].numpy() for i in range(len(train_dataset))],
            dtype=torch.float32,
        )
        pos_counts = train_labels.sum(dim=0)
        neg_counts = len(train_labels) - pos_counts
        pos_weight = torch.clamp(neg_counts.float() / pos_counts.float(), min=1.0).to(device)
        print(f"pos_weight: {pos_weight.tolist()}")
        criterion = get_loss_fn(args.loss_fn, pos_weight=pos_weight)
    else:
        criterion = get_loss_fn(args.loss_fn)
    print(f"损失函数: {args.loss_fn}")
    if hasattr(criterion, 'pos_weight') and criterion.pos_weight is not None:
        print(f"  pos_weight 均值: {criterion.pos_weight.mean().item():.2f}")

    scaler = GradScaler()

    # 训练日志
    os.makedirs(args.output_dir, exist_ok=True)
    logger = TrainingLogger(args.output_dir)

    # 早停器
    early_stop_metric = args.early_stop_metric  # "auc" 或 "f1"
    early_stopper = EarlyStopper(patience=args.early_stop_patience, min_delta=0.001, mode="max")

    best_macro_f1 = 0.0
    best_val_auc = 0.0
    global_step = 0
    stopped_epoch = None
    start_epoch = 0

    # 断点续训：从 latest.pt 恢复模型/优化器/调度器/最佳指标
    latest_path = os.path.join(args.output_dir, "latest.pt")
    if getattr(args, "resume", False) and os.path.exists(latest_path):
        ck = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.current_step = ck["scheduler_step"]
        start_epoch = ck["epoch"] + 1
        best_macro_f1 = ck.get("best_macro_f1", 0.0)
        best_val_auc = ck.get("best_val_auc", 0.0)
        logger.history = ck.get("history", logger.history)
        print(f"[resume] 从 {latest_path} 恢复：已完成 {ck['epoch']+1} 轮，"
              f"继续第 {start_epoch+1} 轮；best AUC={best_val_auc:.4f}")

    for epoch in range(start_epoch, args.epochs):
        if stopped_epoch is not None and epoch >= stopped_epoch:
            break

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
                    wandb.log({
                        "train/loss": loss.item() * args.grad_accum_steps,
                        "train/lr": scheduler.get_lr()[0],
                    }, step=global_step)

            total_loss += loss.item() * args.grad_accum_steps

            if step % 20 == 0:
                mem = get_gpu_memory_info()
                print(f"Epoch {epoch} Step {step}/{len(train_loader)} Loss: {loss.item():.4f} "
                      f"LR: {scheduler.get_lr()[0]:.2e} GPU: {mem['allocated_mb']:.0f}MB")

        avg_loss = total_loss / len(train_loader)
        epoch_time = time.time() - epoch_start

        print(f"\n=== Epoch {epoch+1}/{args.epochs} 完成, 平均Loss: {avg_loss:.4f}, 耗时: {format_time(epoch_time)} ===")
        print("验证集评估：")
        val_metrics = evaluate_full(model, val_loader, device, args.fusion_type)
        val_macro_f1 = val_metrics.get("macro_avg", {}).get("F1", 0)
        val_auc = val_metrics.get("macro_avg", {}).get("AUC", 0)

        # 记录日志
        logger.log_epoch(epoch, avg_loss, val_metrics, scheduler.get_lr()[0], epoch_time)

        if wandb:
            wandb.log({
                "val/macro_auc": val_auc,
                "val/macro_f1": val_macro_f1,
                "val/micro_f1": val_metrics.get("micro_avg", {}).get("F1", 0),
                "epoch": epoch,
            }, step=global_step)

        # 保存最佳模型（基于 Macro F1）
        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            best_path = os.path.join(args.output_dir, "best_model_f1.pt")
            save_model_with_config(model, best_path, {
                "fusion_type": args.fusion_type,
                "vis_token_pos": getattr(args, "vis_token_pos", "end"),
                "loss_fn": args.loss_fn,
                "sampler": args.sampler,
                "augmentation": args.augmentation,
                "lora_rank": args.lora_rank,
                "data_ratio": args.data_ratio,
                "epoch": epoch,
                "val_macro_f1": val_macro_f1,
                "val_macro_auc": val_auc,
            })
            print(f"保存最佳模型（Macro F1），Val Macro F1={best_macro_f1:.4f}, Val Macro AUC={val_auc:.4f}")

        # 也保存最佳 AUC 模型
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_auc_path = os.path.join(args.output_dir, "best_model_auc.pt")
            save_model_with_config(model, best_auc_path, {
                "fusion_type": args.fusion_type,
                "vis_token_pos": getattr(args, "vis_token_pos", "end"),
                "loss_fn": args.loss_fn,
                "sampler": args.sampler,
                "augmentation": args.augmentation,
                "lora_rank": args.lora_rank,
                "data_ratio": args.data_ratio,
                "epoch": epoch,
                "val_macro_auc": val_auc,
                "val_macro_f1": val_macro_f1,
            })

        # 保存 latest.pt（每轮覆盖，用于中断续训；约 1.9GB）
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler_step": scheduler.current_step,
            "epoch": epoch,
            "best_macro_f1": best_macro_f1,
            "best_val_auc": best_val_auc,
            "history": logger.history,
        }, latest_path)

        # 早停判断值
        if early_stop_metric == "auc":
            early_stop_value = val_auc
        else:
            early_stop_value = val_macro_f1

        # 早停检查
        if early_stopper.step(early_stop_value):
            stopped_epoch = epoch + 1
            print(f"\n早停触发！Macro {early_stop_metric.upper()} 在 {early_stopper.patience} 个 epoch 内未改善。")
            print(f"最佳 Macro AUC: {best_val_auc:.4f}, 最佳 Macro F1: {best_macro_f1:.4f}")
            break

    # 保存训练曲线和日志
    logger.plot_curves(os.path.join(args.output_dir, "training_curves.png"))
    logger.save_history(os.path.join(args.output_dir, "training_history.json"))

    final_lr = scheduler.get_lr()[0]
    print(f"\n训练完成！最终 LR: {final_lr:.2e}")
    print(f"最佳 Val Macro F1: {best_macro_f1:.4f}")
    print(f"最佳 Val Macro AUC: {best_val_auc:.4f}")
    if stopped_epoch:
        print(f"训练在第 {stopped_epoch} 个 epoch 因早停结束（预期 {args.epochs} 个 epoch）")
    else:
        print(f"正常完成全部 {args.epochs} 个 epoch")
    print(f"结果保存至: {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--output_dir", type=str, default="outputs/late_fusion_v2")
    parser.add_argument("--fusion_type", type=str, choices=["early", "late"], default="late")
    parser.add_argument("--vis_token_pos", type=str, choices=["end", "front"], default="end",
                        help="早期融合视觉token插入位置：end=末尾(正确)，front=首位(历史错误实现)")
    parser.add_argument("--text_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--epochs", type=int, default=15, help="目标训练轮数")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--data_ratio", type=float, default=1.0, help="训练数据采样比例(0-1]")
    parser.add_argument("--loss_fn", type=str, choices=["bce", "pos_weight_bce", "focal", "focal_auc", "asl"], default="bce")
    parser.add_argument("--sampler", type=str, choices=["random", "weighted"], default="random")
    parser.add_argument("--augmentation", type=str, choices=["normal", "strong"], default="normal")
    parser.add_argument("--early_stop_patience", type=int, default=7)
    parser.add_argument("--early_stop_metric", type=str, choices=["auc", "f1"], default="auc")
    parser.add_argument("--num_workers", type=int, default=2,
                        help="DataLoader 进程数。Windows 下 >4 可能在验证评估阶段死锁（表现为 GPU 利用率 0、日志无输出），建议 0~2")
    parser.add_argument("--text_pool", type=str, choices=["last", "first"], default="last",
                        help="晚期融合文本池化：last=最后一个有效token(正确)，first=首位(历史错误实现)")
    parser.add_argument("--resume", action="store_true", help="从 output_dir/latest.pt 断点续训")
    parser.add_argument("--use_wandb", action="store_true")
    args = parser.parse_args()

    # Windows 下多进程 DataLoader 在验证阶段易死锁（2026-12-03 实测 num_workers=8 卡死）
    if os.name == "nt" and args.num_workers > 4:
        print(f"[warn] Windows 下 num_workers={args.num_workers} 存在 DataLoader 死锁风险，"
              f"建议改用 0~2；如坚持使用请留意验证阶段是否长时间无输出。")

    train(args)
