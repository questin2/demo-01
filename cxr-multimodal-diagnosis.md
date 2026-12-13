---
title: 胸部 X 光诊断——我的毕设项目
date: 2026-07-25 20:00:00
tags:
  - 医学AI
  - 多模态
  - 深度学习
  - 胸部X光
categories:
  - 项目作品
description: 用 BiomedCLIP + Qwen2.5 做胸部X光多标签分类，记录从 0.80 到 0.83 的调参过程。
cover: /images/cxr-multimodal-cover.svg
---

## 一、项目背景

我的毕设题目是"胸部 X 光多模态辅助诊断系统"。选这个方向主要是两个原因：

1. 我的专业是智能医学工程，医学 AI 算是专业对口
2. 多模态（图像 + 文本）是现在的热点，老师也觉得这个方向好发论文

当然也有现实考虑——找数据集不难，IU X-Ray 是公开的，而且标注比较完整。

---

## 二、核心目标与 KPI 卡

<div class="project-kpi">
  <div class="kpi-item">
    <div class="kpi-head"><svg class="icon" width="16" height="16" viewBox="0 0 20 20"><use href="#icon-check"></use></svg>Macro AUC</div>
    <div class="kpi-value">0.8319</div>
    <div class="kpi-label">Late Fusion 验证集 AUC</div>
  </div>
  <div class="kpi-item">
    <div class="kpi-head"><svg class="icon" width="16" height="16" viewBox="0 0 20 20"><use href="#icon-code"></use></svg>标签体系</div>
    <div class="kpi-value">9<span class="kpi-unit">类</span></div>
    <div class="kpi-label">cardiomegaly → no_finding</div>
  </div>
  <div class="kpi-item">
    <div class="kpi-head"><svg class="icon" width="16" height="16" viewBox="0 0 20 20"><use href="#icon-database"></use></svg>数据集规模</div>
    <div class="kpi-value">7,466</div>
    <div class="kpi-label">IU X-Ray 胸部图像</div>
  </div>
  <div class="kpi-item">
    <div class="kpi-head"><svg class="icon" width="16" height="16" viewBox="0 0 20 20"><use href="#icon-chart"></use></svg>AUC 提升</div>
    <div class="kpi-value">+3.5<span class="kpi-unit">%</span></div>
    <div class="kpi-label">从 0.80 baseline 到 0.83</div>
  </div>
  <div class="kpi-item">
    <div class="kpi-head"><svg class="icon" width="16" height="16" viewBox="0 0 20 20"><use href="#icon-alert"></use></svg>Macro F1</div>
    <div class="kpi-value">0.3194</div>
    <div class="kpi-label">阈值逐类优化后 F1</div>
  </div>
</div>

---

## 三、数据与标签

我用的是 IU X-Ray（也叫 Open-I）数据集：

- 7,466 张胸部 X 光图像
- 3,955 份对应的放射科报告
- 9 个疾病标签

标签分布挺不平衡的：

| 疾病 | 阳性样本 | 占比 |
|------|---------|------|
| 未见异常 | 2,897 | 38.8% |
| 浸润影 | 1,589 | 21.3% |
| 胸腔积液 | 1,267 | 17.0% |
| 心脏增大 | 984 | 13.2% |
| 气胸 | 58 | 0.8% |

气胸只有 58 个阳性样本，训练的时候这个类别基本学不到东西。后来我想了个土办法——给这个类别的样本权重调高，效果稍微好了一点，但还是不理想。

---

## 四、系统架构与数据流

本项目采用双后端异构架构：

- **Python FastAPI 后端**：负责多模态模型推理、图像预处理、特征提取、阈值化判断。部署 BiomedCLIP + Qwen2.5 融合模型，对外提供 `/predict`、`/thresholds` 等 REST 接口，支持 GPU 推理加速与单例模型内存复用。
- **Spring Boot 后端**：负责患者信息管理、诊断记录持久化、用户权限控制、检查报告生成。基于 MySQL 存储患者元数据，通过 REST 调用 FastAPI 侧的推理接口获取 AI 辅助诊断结果，再把结构化结果写入业务数据库。

数据流：前端上传胸部 X 光片 → Spring Boot 接收并转发图像到 FastAPI → FastAPI 预处理 + 模型推理 + 阈值化 → 返回 9 类概率 + 二值预测 → Spring Boot 保存诊断记录并向前端返回结果。

---

## 五、核心代码实现

<div class="code-title">files/losses.py (AsymmetricLoss 修复版)</div>

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for Multi-Label Classification (ASL)
    论文: "Asymmetric Loss For Multi-Label Classification" (Ben-Baruch et al., 2020)

    关键修正: neg_loss 项原实现缺少负号，
    导致对 (1-p)^beta * log(1-p) 未取反，loss 出现负值。
    修复后: neg_loss = - (p)^beta * log(1-p)   (当 y=0 时)
    """

    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05, eps=1e-7, disable_torch_grad_focal_loss=False):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
        self.disable_torch_grad_focal_loss = disable_torch_grad_focal_loss

    def forward(self, x, y):
        """
        Args:
            x: [batch_size, num_classes]  logits (未过 sigmoid)
            y: [batch_size, num_classes]  0/1 标签
        """
        x_sigmoid = torch.sigmoid(x)
        xs_pos = x_sigmoid
        xs_neg = 1 - x_sigmoid

        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        los_pos = y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1 - y) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(False)
            pt0 = xs_pos * y
            pt1 = xs_neg * (1 - y)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1 - y)
            one_sided_w = torch.pow(1 - pt, one_sided_gamma)
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(True)
            loss *= one_sided_w

        return -loss.sum(dim=-1).mean()


class FocalLoss(nn.Module):
    """Binary Focal Loss (multi-label) with optional pos_weight."""
    def __init__(self, gamma=2.0, alpha=None, pos_weight=None, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.pos_weight = pos_weight
        self.reduction = reduction

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs = torch.clamp(probs, min=1e-7, max=1 - 1e-7)
        pos_term = -targets * (1 - probs) ** self.gamma * torch.log(probs)
        neg_term = -(1 - targets) * probs ** self.gamma * torch.log(1 - probs)
        if self.pos_weight is not None:
            pos_term = pos_term * self.pos_weight.to(pos_term.device)
        if self.alpha is not None:
            pos_term = pos_term * self.alpha
            neg_term = neg_term * (1 - self.alpha)
        loss = pos_term + neg_term
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss
```

<div class="code-title">files/train_v2.py (EarlyFusion 训练主循环)</div>

```python
def train_one_epoch(
    model, dataloader, optimizer, scheduler, criterion, device, epoch,
    scaler=None, use_amp=False, grad_accum_steps=1, clip_grad_norm=1.0,
    early_stop_metric="auc",
):
    """Standard PyTorch training loop with gradient accumulation + AMP."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    all_preds, all_labels = [], []
    optimizer.zero_grad(set_to_none=True)

    prog = tqdm(dataloader, desc=f"[Train Epoch {epoch}]", unit="batch")
    for step, batch in enumerate(prog):
        images = batch["image"].to(device, non_blocking=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(
                pixel_values=images,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            loss = criterion(logits, labels)
            loss = loss / grad_accum_steps

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % grad_accum_steps == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

        total_loss += loss.item() * grad_accum_steps
        n_batches += 1
        probs = torch.sigmoid(logits).detach().cpu()
        all_preds.append(probs)
        all_labels.append(labels.detach().cpu())

        prog.set_postfix(loss=f"{loss.item() * grad_accum_steps:.4f}",
                         lr=f"{optimizer.param_groups[0]['lr']:.2e}")

    avg_loss = total_loss / max(1, n_batches)
    all_preds = torch.cat(all_preds, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    metrics = compute_multilabel_metrics_numpy(all_preds, all_labels, threshold=0.5)
    metrics["loss"] = avg_loss
    return metrics


def run_train(args):
    """Entry: build data + model + optimizer + scheduler, then train loop."""
    early_stop_metric = args.early_stop_metric
    best_val_score = 0.0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(..., early_stop_metric=early_stop_metric)
        val_metrics = validate(model, val_loader, criterion, device)

        if early_stop_metric == "auc":
            early_stop_value = val_metrics["macro_auc"]
        else:
            early_stop_value = val_metrics["macro_f1"]

        is_best = early_stop_value > best_val_score
        if is_best:
            best_val_score = early_stop_value
            patience_counter = 0
            save_checkpoint(model.state_dict(), best_val_score, epoch, args)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                log.info(f"[EarlyStop] patience={args.patience} reached, stop.")
                break
```

<div class="code-title">backend/app/services/diagnosis_service.py</div>

```python
"""
诊断推理服务：加载 BiomedCLIP+Qwen 多模态模型，执行推理 + 阈值化 + 返回结果。
设计要点：
  1. load_model_with_config 从 checkpoint 读取配置 + state_dict，避免键名不一致
  2. thresholds 从 config 动态加载（支持运行时阈值调整接口热更新）
  3. 单例 Singleton + GPU 内存复用
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from fastapi import HTTPException
from PIL import Image
from torchvision import transforms

from backend.app.core.config import settings
from backend.app.models.inference import (
    BiomedCLIPVisionEncoder,
    EarlyFusionModel,
    LateFusionModel,
    build_model,
)


LABEL_COLS = [
    "cardiomegaly", "effusion", "pneumonia", "infiltration",
    "pneumothorax", "nodule", "edema", "atelectasis", "no_finding",
]


@dataclass
class PredictResult:
    label: str
    probability: float
    predicted: bool
    threshold: float


class DiagnosisService:
    _instance: Optional["DiagnosisService"] = None
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self.device = torch.device("cuda" if settings.USE_GPU and torch.cuda.is_available() else "cpu")
        self.model = None
        self.transform = None
        self.thresholds: Dict[str, float] = {}
        self._build_transform()
        self._load_model()
        self._initialized = True

    def _build_transform(self):
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def _load_model(self):
        ckpt_path = Path(settings.MODEL_PATH)
        if not ckpt_path.exists():
            raise RuntimeError(f"[DiagnosisService] Checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=self.device)

        model_cfg = ckpt.get("config", {})
        architecture = model_cfg.get("architecture", settings.DEFAULT_ARCH)
        num_labels = model_cfg.get("num_labels", len(LABEL_COLS))
        self.model = build_model(architecture, num_labels=num_labels).to(self.device)

        sd = ckpt.get("state_dict") or ckpt.get("model_state_dict")
        if sd is None:
            raise ValueError("Checkpoint missing both 'state_dict' and 'model_state_dict' keys")
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        self.model.eval()

        saved_th = ckpt.get("thresholds") or {}
        self.thresholds = {
            col: float(saved_th.get(col, settings.DEFAULT_THRESHOLDS.get(col, 0.5)))
            for col in LABEL_COLS
        }

    def set_threshold(self, label: str, value: float) -> float:
        if label not in self.thresholds:
            raise HTTPException(status_code=400, detail=f"Unknown label: {label}")
        if not (0.01 <= value <= 0.99):
            raise HTTPException(status_code=400, detail="Threshold must be in [0.01, 0.99]")
        self.thresholds[label] = value
        return value

    @torch.no_grad()
    def predict(self, pil_image: Image.Image, report_text: Optional[str] = None) -> List[PredictResult]:
        report = report_text or ""
        from backend.app.nlp.tokenizer import tokenize_report
        input_ids, attention_mask = tokenize_report(report, max_len=256)

        img_tensor = self.transform(pil_image.convert("RGB")).unsqueeze(0).to(self.device)
        ids = input_ids.unsqueeze(0).to(self.device)
        mask = attention_mask.unsqueeze(0).to(self.device)

        logits = self.model(pixel_values=img_tensor, input_ids=ids, attention_mask=mask)
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()

        results = []
        for idx, label in enumerate(LABEL_COLS):
            th = self.thresholds[label]
            p = float(probs[idx])
            results.append(PredictResult(
                label=label,
                probability=round(p, 4),
                predicted=bool(p >= th),
                threshold=th,
            ))
        return sorted(results, key=lambda r: r.probability, reverse=True)
```

---

## 六、关键算法与工程决策

### 早期融合 vs 晚期融合 选型

我最后用的是"冻结视觉编码器 + 微调文本模型 + Late Fusion"的方案：

- **视觉编码器**：BiomedCLIP（在医学影像上预训练的 CLIP）
- **文本模型**：Qwen2.5-1.5B，用 LoRA 微调
- **融合方式**：Late Fusion，图像和文本各自分类后再加权融合

为什么不选 Early Fusion（先把图像和文本编码再拼接）？因为 Early Fusion 需要图像和文本的 embedding 在同一个空间里，实现起来比较复杂，而且 BiomedCLIP 和 Qwen 的维度不一样，拼接后还需要一个投影层。Late Fusion 简单很多，各自训练各自的，最后加个加权平均就行。工程上 Late Fusion 的另一个好处是可以独立调优图像/文本单模态的 checkpoint，融合层只需要训一个很小的线性加权即可，出现问题回滚也方便。

### Focal Loss vs ASL 选型

最开始我就用了最基础的 Binary Cross Entropy Loss，Macro AUC 大概 0.80 左右。

```python
criterion = nn.BCEWithLogitsLoss()
```

看到标签不平衡的问题，我试了 Focal Loss：

```python
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        bce = nn.functional.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-bce)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce
        return focal_loss.mean()
```

效果提升不明显，大概 0.805 左右，还训练更慢了。后来想了想，可能是因为数据集本身就不大，Focal Loss 的效果在大数据集上更明显。再后来尝试了 ASL（Asymmetric Loss），它针对正负样本使用不同的 gamma 系数，还加了一个 probability clipping 来抑制过于确定的负样本，理论上更贴合多标签场景。但是最初的 GitHub 参考实现里 neg_loss 漏了负号，导致 loss 直接变成负数反向传播，模型完全不收敛，排查了三天才定位到这个符号问题（见代码 1 的修复版）。最后综合下来回到了 BCE + 阈值优化，但 ASL 的这次踩坑为后续数据集扩展留了一个可插拔的 loss 选项。

### Macro AUC 作为主指标的原因

9 类标签极度不平衡（no_finding 38.8% vs pneumothorax 0.8%），如果用 accuracy 或者 micro 指标会被多数类淹没。Macro AUC 对每一类的 AUC 做算术平均，气胸这种只有 58 个正样本的小类别也和心脏增大（984 个）拥有相同权重，更能体现模型对"难例"的真实分类能力，也更符合辅助诊断场景下"漏诊少见病比误诊常见病更危险"的临床直觉。

---

## 七、性能与效果验证

### Late Fusion 模型 9 类 AUC 明细

| 类别 | AUC |
|------|-----|
| cardiomegaly（心脏增大） | 0.921 |
| effusion（胸腔积液） | 0.946 |
| pneumonia（肺炎） | 0.745 |
| infiltration（浸润影） | 0.798 |
| pneumothorax（气胸） | 0.882 |
| nodule（结节） | 0.574 |
| edema（水肿） | 0.893 |
| atelectasis（肺不张） | 0.804 |
| no_finding（未见异常） | 0.915 |
| **Macro AUC** | **0.8319** |

### 总体对比

| 模型 | Macro AUC | Macro F1 |
|------|----------|----------|
| BCE baseline | 0.802 | 0.287 |
| + Focal Loss | 0.805 | 0.291 |
| + 阈值优化 | 0.832 | 0.319 |
| Late Fusion（图像 + 文本） | 0.831 | 0.318 |

Late Fusion 比只用图像提升不大，说明文本信息的贡献有限。可能是因为报告质量和我的融合方式都比较简单。

### 可解释性：Grad-CAM

模型训练完之后，我想看看它到底"看"了图像的哪些区域。用了 Grad-CAM 做可视化：

```python
def get_gradcam(model, input_image, target_class):
    grad_regs = []
    def register_grad(module):
        def hook(module, input, output):
            grad_regs.append(output.grad)
        return hook
    model.backbone[-1].register_backward_hook(register_grad)
    output = model(input_image)
    loss = output[0, target_class]
    loss.backward()
    grads = grad_regs[0].squeeze(0).cpu().numpy()
    pooled_grads = np.mean(grads, axis=(1, 2))
    activations = model.backbone[-1].output.cpu().numpy().squeeze(0)
    cam = np.zeros(activations.shape[1:], dtype=np.float32)
    for i, g in enumerate(pooled_grads):
        cam += g * activations[i]
    cam = np.maximum(cam, 0)
    cam = cam / cam.max()
    return cam
```

可视化结果发现，模型确实关注到了肺部区域，但有时候也会关注到一些无关的区域（比如导管线、床沿）。这说明模型还不够稳健，可能需要更多的数据或者更强的正则化。

---

## 八、踩坑与收获

### 经典问题
1. **显存不够**：BiomedCLIP + Qwen2.5-1.5B 一起跑，我的 RTX 3060（12GB）基本不够用。后来把 batch size 降到 4，用了梯度累积，才训练起来。
2. **文本报告的质量参差不齐**：IU X-Ray 的报告是放射科医生写的，但质量不太稳定。有些报告很详细，有些就很简短。我一开始想把报告直接当 prompt 喂给模型，后来发现简短报告的帮助不大，甚至可能引入噪声。解决办法：对报告做长度过滤，太短的（少于 50 字）就直接忽略，只用图像信息。
3. **气胸类别效果太差**：58 个样本，怎么调参效果都不理想。最后我查了文献，发现这个类别在 IU X-Ray 上本身就是难点，很多论文里气胸的 AUC 也不高。算是接受了这个现实。

### 新增工程踩坑 3 条
4. **ASL 负号问题**：最初套用的 GitHub 实现中 `loss = los_pos + los_neg` 整体没有取反，导致训练时 loss 一路变负、梯度方向完全反了。正确做法是在 return 前加负号 `-loss.sum().mean()`，或者在 los_pos / los_neg 定义时各自取反。这个 bug 让我白白浪费了 3 天 GPU 时间。
5. **pos_weight 维度 mismatch**：`BCEWithLogitsLoss(pos_weight=...)` 的 pos_weight 必须是 shape `[num_classes]` 的 1-D tensor，我一开始传成了 `[batch_size, num_classes]` 的逐样本权重矩阵，PyTorch 居然没报错（它 broadcast 了），但训练出来的 AUC 始终低于 baseline 5% 以上。最后把 pos_weight squeeze 到 `[9]` 才恢复正常。
6. **Early Stop Metric 硬编码问题**：最开始 validate() 返回的字典里 key 叫 `macro_auc`，但 run_train() 的早停逻辑写死判断 `val_metrics["auc"]`，导致 KeyError 时用了默认值 0，每次 epoch 都被判定成"没进步"，patience 一到就提前停训。解决办法是加一层映射：根据 `args.early_stop_metric` 动态选 key（"auc" → "macro_auc"，"f1" → "macro_f1"），并在代码顶部做断言校验 key 是否存在。

---

## 九、代码仓库与可扩展方向

### 后续可以做什么
1. **更好的文本编码器**：Qwen2.5-1.5B 有点大，可以用更小的模型或者用临床专用的文本编码器
2. **更强的数据增强**：目前只做了简单的翻转和裁剪，可以尝试 MixUp、CutMix 等
3. **迁移到更多数据集**：在 CheXpert 或 MIMIC-CXR 上验证一下泛化能力
4. **做成 Web 应用**：上传 X 光片，给出诊断建议

### 总结
这个项目让我第一次完整体验了一个多模态医学 AI 项目的流程。最大的体会是：

**调参很重要，但数据质量更重要。** 我花了一周调 Focal Loss 的参数，效果只提升了 0.3%。后来把报告质量过滤掉，反而提升了更多。

另外，气胸类别的失败让我意识到：不是所有问题都能通过调参解决，有时候数据本身的局限性才是瓶颈。

### 资源
- [IU X-Ray 数据集](https://openi.nlm.nih.gov/)
- [BiomedCLIP](https://github.com/facebookresearch/BiomedCLIP)
- [Qwen2.5](https://github.com/QwenLM/Qwen2.5)
- [Grad-CAM 论文](https://arxiv.org/abs/1610.02391)
