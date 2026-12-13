"""
通用工具函数：学习率调度、显存监控、训练辅助
"""

import os
import time
import json
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class WarmupCosineScheduler:
    """
    余弦退火 + 线性warmup学习率调度器
    """
    def __init__(self, optimizer, warmup_steps, total_steps, min_lr_ratio=0.01):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.current_step = 0

    def step(self):
        self.current_step += 1
        step = self.current_step

        for i, base_lr in enumerate(self.base_lrs):
            if step < self.warmup_steps:
                # 线性warmup
                lr = base_lr * (step / self.warmup_steps)
            else:
                # 余弦退火
                progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
                lr = base_lr * (self.min_lr_ratio + (1 - self.min_lr_ratio) * 0.5 * (1 + torch.cos(torch.tensor(progress * 3.141592653589793))))
            self.optimizer.param_groups[i]["lr"] = float(lr)

    def get_lr(self):
        return [group["lr"] for group in self.optimizer.param_groups]


class TrainingLogger:
    """训练过程日志记录器，支持保存训练曲线"""
    def __init__(self, log_dir):
        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir
        self.history = {
            "train_loss": [],
            "val_auc": [],
            "val_f1": [],
            "learning_rate": [],
            "epoch_time": [],
        }

    def log_epoch(self, epoch, train_loss, val_metrics, lr, epoch_time):
        self.history["train_loss"].append(train_loss)
        self.history["val_auc"].append(val_metrics.get("macro_avg", {}).get("AUC", 0))
        self.history["val_f1"].append(val_metrics.get("macro_avg", {}).get("F1", 0))
        self.history["learning_rate"].append(lr)
        self.history["epoch_time"].append(epoch_time)

    def plot_curves(self, save_path=None):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        epochs = range(1, len(self.history["train_loss"]) + 1)

        axes[0, 0].plot(epochs, self.history["train_loss"], "b-o", label="Train Loss")
        axes[0, 0].set_title("Training Loss")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        axes[0, 1].plot(epochs, self.history["val_auc"], "r-s", label="Val AUC")
        axes[0, 1].set_title("Validation AUC")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("AUC")
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        axes[1, 0].plot(epochs, self.history["val_f1"], "g-^", label="Val F1")
        axes[1, 0].set_title("Validation F1")
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("F1")
        axes[1, 0].legend()
        axes[1, 0].grid(True)

        axes[1, 1].plot(epochs, self.history["learning_rate"], "m-d", label="LR")
        axes[1, 1].set_title("Learning Rate")
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].set_ylabel("LR")
        axes[1, 1].legend()
        axes[1, 1].grid(True)

        plt.tight_layout()
        if save_path is None:
            save_path = os.path.join(self.log_dir, "training_curves.png")
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"训练曲线已保存: {save_path}")

    def save_history(self, path=None):
        if path is None:
            path = os.path.join(self.log_dir, "training_history.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)


def get_gpu_memory_info():
    """获取GPU显存详细信息"""
    if not torch.cuda.is_available():
        return {"allocated_mb": 0, "reserved_mb": 0, "max_allocated_mb": 0}
    return {
        "allocated_mb": torch.cuda.memory_allocated() / 1024 / 1024,
        "reserved_mb": torch.cuda.memory_reserved() / 1024 / 1024,
        "max_allocated_mb": torch.cuda.max_memory_allocated() / 1024 / 1024,
    }


def format_time(seconds):
    """格式化时间显示"""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h {m}m {s}s"
    return f"{m}m {s}s"


def save_model_with_config(model, path, config_dict):
    """保存模型权重和配置信息"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    checkpoint = {
        "state_dict": model.state_dict(),
        "config": config_dict,
    }
    torch.save(checkpoint, path)


def load_model_with_config(path, model):
    """加载模型权重和配置"""
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"])
    return checkpoint.get("config", {})
