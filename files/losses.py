"""
损失函数模块：提供多种类别不平衡处理方案
- BCEWithLogitsLoss（基线）
- pos_weight BCE（按类别逆频率加权）
- Focal Loss（多标签版本）
- Asymmetric Loss (ASL)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for multi-label classification
    参考: https://github.com/Alibaba-MIIL/ASL

    核心思想：
    - 对正样本使用 gamma focusing（降低易分负样本的权重）
    - 对负样本使用 beta asymmetry（保留难分负样本的信息）
    - 特别适合多标签长尾分布
    """

    def __init__(self, alpha=1.0, beta=4.0, gamma=1.5, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        """
        Args:
            logits: [B, C] 模型输出（未过sigmoid）
            targets: [B, C] 真实标签 (0/1)
        Returns:
            loss: scalar
        """
        # sigmoid probabilities
        probs = torch.sigmoid(logits)

        # Asymmetric focalizing
        # 正样本: (1 - p)^gamma * log(p)
        # 负样本: p^beta * log(1 - p)
        pos_loss = torch.where(
            targets == 1,
            -(1 - probs) ** self.gamma * torch.log(torch.clamp(probs, min=1e-7)),
            torch.zeros_like(probs)
        )

        neg_loss = torch.where(
            targets == 0,
            -probs ** self.beta * torch.log(torch.clamp(1 - probs, min=1e-7)),
            torch.zeros_like(probs)
        )

        loss = self.alpha * (pos_loss + neg_loss)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


def get_loss_fn(loss_type="bce", pos_weight=None):
    """
    获取损失函数

    Args:
        loss_type: 损失函数类型
            - "bce": 标准BCE
            - "pos_weight_bce": pos_weight加权BCE
            - "focal": Focal Loss
            - "focal_auc": Focal Loss + AUC代理损失 (论文Exp-3)
            - "asl": Asymmetric Loss
        pos_weight: 可选的 pos_weight 张量 [C]

    Returns:
        criterion: 损失函数
    """
    if loss_type == "bce":
        return nn.BCEWithLogitsLoss()

    elif loss_type == "pos_weight_bce":
        if pos_weight is None:
            raise ValueError("pos_weight_bce requires pos_weight tensor")
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    elif loss_type == "focal":
        return FocalLoss(gamma=2.0, alpha=0.25)

    elif loss_type == "focal_auc":
        # 论文2.4节 AUC优化策略：Focal Loss + AUC代理损失
        # L_total = 0.7 * L_Focal + 0.3 * L_AUC-proxy
        return FocalAUCLoss(focal_weight=0.7, auc_weight=0.3, gamma=2.0, alpha=0.25)

    elif loss_type == "asl":
        return AsymmetricLoss(alpha=1.0, beta=4.0, gamma=1.5)

    else:
        raise ValueError(f"Unknown loss function: {loss_type}")


class FocalLoss(nn.Module):
    """
    多标签 Focal Loss
    L = -alpha * (1-p)^gamma * log(p)  for positive
    L = -(1-alpha) * p^gamma * log(1-p) for negative
    """

    def __init__(self, gamma=2.0, alpha=0.25, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)

        pos_loss = -self.alpha * (1 - probs) ** self.gamma * torch.log(torch.clamp(probs, min=1e-7))
        neg_loss = -(1 - self.alpha) * probs ** self.gamma * torch.log(torch.clamp(1 - probs, min=1e-7))

        loss = targets * pos_loss + (1 - targets) * neg_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


def compute_pos_weights(labels, num_classes, device):
    """
    计算每类的 pos_weight = 负样本数 / 正样本数

    Args:
        labels: [N, C] 训练集标签
        num_classes: 类别数
        device: 设备

    Returns:
        pos_weight: [C] 权重张量
    """
    pos_counts = labels.sum(dim=0).float()
    neg_counts = len(labels) - pos_counts

    # 避免除零，设置最小正样本数为1
    pos_counts = torch.clamp(pos_counts, min=1)
    pos_weight = neg_counts / pos_counts

    return pos_weight.to(device)


class FocalAUCLoss(nn.Module):
    """
    Focal Loss + AUC代理损失（论文2.4节, 公式2-16~2-18）

    AUC = P(s_i > s_j | y_i=1, y_j=0)，直接优化正负样本对的排序关系。
    采用基于sigmoid的成对排序代理损失近似0-1排序损失：
    L_AUC-proxy = (1/|P|) * Σ log(1 + exp(-(s_i - s_j)))

    联合损失: L_total = w_focal * L_Focal + w_auc * L_AUC-proxy
    论文配置: w_focal=0.7, w_auc=0.3, gamma=2.0
    """

    def __init__(self, focal_weight=0.7, auc_weight=0.3, gamma=2.0, alpha=0.25,
                 max_pairs=10000, reduction="mean"):
        super().__init__()
        self.focal_weight = focal_weight
        self.auc_weight = auc_weight
        self.focal = FocalLoss(gamma=gamma, alpha=alpha, reduction=reduction)
        self.max_pairs = max_pairs

    def forward(self, logits, targets):
        """
        Args:
            logits: [B, C] 模型输出（未过sigmoid）
            targets: [B, C] 真实标签 (0/1)
        Returns:
            loss: scalar, 联合损失
        """
        # Focal Loss部分
        focal_loss = self.focal(logits, targets)

        # AUC代理损失部分：逐类计算成对排序损失
        auc_loss = torch.tensor(0.0, device=logits.device)
        num_classes = logits.size(1)

        for c in range(num_classes):
            class_logits = logits[:, c]
            class_targets = targets[:, c]

            pos_mask = class_targets == 1
            neg_mask = class_targets == 0

            pos_logits = class_logits[pos_mask]
            neg_logits = class_logits[neg_mask]

            if len(pos_logits) == 0 or len(neg_logits) == 0:
                continue

            # 采样限制：当正负样本对数量过大时随机采样
            num_pairs = len(pos_logits) * len(neg_logits)
            if num_pairs > self.max_pairs:
                # 随机采样正负样本
                perm_pos = torch.randperm(len(pos_logits), device=logits.device)[:self.max_pairs // len(neg_logits) + 1]
                perm_neg = torch.randperm(len(neg_logits), device=logits.device)[:self.max_pairs // len(pos_logits) + 1]
                pos_logits = pos_logits[perm_pos]
                neg_logits = neg_logits[perm_neg]

            # 成对差值: s_i - s_j (正样本logit - 负样本logit)
            diff = pos_logits.unsqueeze(1) - neg_logits.unsqueeze(0)  # [num_pos, num_neg]
            # L_AUC-proxy = mean(log(1 + exp(-diff)))
            # 用 softplus 等价替代 log1p(exp(.))，避免 -diff 过大时 exp 溢出为 inf
            class_auc_loss = F.softplus(-diff).mean()
            auc_loss = auc_loss + class_auc_loss

        auc_loss = auc_loss / num_classes

        return self.focal_weight * focal_loss + self.auc_weight * auc_loss


if __name__ == "__main__":
    # 简单测试
    print("Testing loss functions...")

    logits = torch.randn(8, 8)
    targets = torch.randint(0, 2, (8, 8)).float()

    bce = nn.BCEWithLogitsLoss()
    print(f"BCE Loss: {bce(logits, targets):.4f}")

    focal = FocalLoss(gamma=2.0, alpha=0.25)
    print(f"Focal Loss: {focal(logits, targets):.4f}")

    asl = AsymmetricLoss(alpha=1.0, beta=4.0, gamma=1.5)
    print(f"ASL Loss: {asl(logits, targets):.4f}")

    pw = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    pw_bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    print(f"PosWeight BCE Loss: {pw_bce(logits, targets):.4f}")

    focal_auc = FocalAUCLoss(focal_weight=0.7, auc_weight=0.3, gamma=2.0, alpha=0.25)
    print(f"Focal+AUC Loss: {focal_auc(logits, targets):.4f}")

    print("All loss functions passed!")
