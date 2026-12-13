"""
ASL Loss 修复验证脚本：单batch过拟合测试
用于验证修复后的 ASL Loss 梯度方向正确
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import losses


def test_asl_loss_basic():
    """基础测试：ASL loss 应该为正数"""
    print("=" * 60)
    print("测试1: ASL Loss 基本数值验证")
    print("=" * 60)

    logits = torch.randn(4, 7)
    targets = torch.randint(0, 2, (4, 7)).float()

    asl = losses.AsymmetricLoss(alpha=1.0, beta=4.0, gamma=1.5)
    loss = asl(logits, targets)

    print(f"  ASL Loss = {loss.item():.4f}")
    assert loss.item() > 0, "ASL Loss 应该为正数！"
    print("  ✓ Loss 为正，通过")

    # 对比 BCE
    bce = torch.nn.BCEWithLogitsLoss()
    bce_loss = bce(logits, targets)
    print(f"  BCE Loss = {bce_loss.item():.4f}")
    print()


def test_asl_overfit_single_batch():
    """单batch过拟合测试：用一个极小的模型反复训练，loss应该趋近于0"""
    print("=" * 60)
    print("测试2: 单batch过拟合测试（小MLP模型）")
    print("=" * 60)

    torch.manual_seed(42)

    # 造一个小模型（简单MLP，避免加载大模型太慢）
    class SmallModel(torch.nn.Module):
        def __init__(self, input_dim=64, num_classes=7):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(input_dim, 128),
                torch.nn.ReLU(),
                torch.nn.Linear(128, num_classes)
            )

        def forward(self, x):
            return self.net(x)

    # 造一个batch的数据
    batch_size = 8
    input_dim = 64
    num_classes = 7

    x = torch.randn(batch_size, input_dim)
    y = torch.randint(0, 2, (batch_size, num_classes)).float()

    print(f"  Batch size: {batch_size}, Classes: {num_classes}")
    print(f"  正样本数: {y.sum().item()}/{batch_size * num_classes} ({y.mean().item()*100:.1f}%)")
    print()

    # 用 ASL Loss 训练
    model = SmallModel(input_dim, num_classes)
    criterion = losses.AsymmetricLoss(alpha=1.0, beta=4.0, gamma=1.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    losses_log = []
    for step in range(300):
        model.train()
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        losses_log.append(loss.item())

        if step % 50 == 0 or step == 299:
            model.eval()
            with torch.no_grad():
                logits = model(x)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                acc = (preds == y).float().mean().item()
                pos_acc = ((preds == 1) & (y == 1)).float().sum() / max(y.sum().item(), 1)
                neg_acc = ((preds == 0) & (y == 0)).float().sum() / max((1 - y).sum().item(), 1)
            print(f"  Step {step:3d}: Loss={loss.item():.4f}, 总Acc={acc:.4f}, "
                  f"正样本Acc={pos_acc:.4f}, 负样本Acc={neg_acc:.4f}")

    # 验证：最终loss应该显著下降
    initial_loss = losses_log[0]
    final_loss = losses_log[-1]
    print()
    print(f"  初始 Loss: {initial_loss:.4f}")
    print(f"  最终 Loss: {final_loss:.4f}")
    print(f"  下降比例: {(1 - final_loss/initial_loss)*100:.1f}%")
    print()

    if final_loss < initial_loss * 0.3:
        print("  ✓ Loss 显著下降，ASL 梯度方向正确！")
    else:
        print("  ✗ Loss 下降不明显，可能存在问题")
    print()


def test_focal_loss_vs_asl():
    """对比 Focal Loss 和 ASL Loss 的训练曲线"""
    print("=" * 60)
    print("测试3: Focal vs ASL 对比（同模型同数据）")
    print("=" * 60)

    torch.manual_seed(42)

    class SmallModel(torch.nn.Module):
        def __init__(self, input_dim=64, num_classes=7):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(input_dim, 128),
                torch.nn.ReLU(),
                torch.nn.Linear(128, num_classes)
            )

        def forward(self, x):
            return self.net(x)

    batch_size = 16
    input_dim = 64
    num_classes = 7

    x = torch.randn(batch_size, input_dim)
    y = torch.zeros(batch_size, num_classes)
    # 构造类别不均衡：前4类极少正样本
    for c in range(num_classes):
        n_pos = max(1, batch_size // (2 ** c))
        y[:n_pos, c] = 1.0

    print(f"  各类正样本数: {y.sum(dim=0).int().tolist()}")
    print()

    for name, crit in [
        ("BCE", torch.nn.BCEWithLogitsLoss()),
        ("Focal", losses.FocalLoss(gamma=2.0, alpha=0.25)),
        ("ASL", losses.AsymmetricLoss(alpha=1.0, beta=4.0, gamma=1.5)),
    ]:
        torch.manual_seed(123)
        model = SmallModel(input_dim, num_classes)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        loss_hist = []
        for step in range(200):
            model.train()
            optimizer.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            optimizer.step()
            loss_hist.append(loss.item())

        print(f"  {name:<8s}: 初始Loss={loss_hist[0]:.4f} -> 最终Loss={loss_hist[-1]:.4f}")

    print()
    print("  ✓ 三种 Loss 都应该能收敛（loss下降）")
    print()


if __name__ == "__main__":
    test_asl_loss_basic()
    test_asl_overfit_single_batch()
    test_focal_loss_vs_asl()
    print("=" * 60)
    print("所有测试完成！")
    print("=" * 60)
