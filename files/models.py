"""
模型定义：
- VisionEncoder: 封装 BiomedCLIP 图像编码器（冻结权重）
- TextEncoder: 封装轻量LLM（Qwen2.5-1.5B/0.5B），配合LoRA微调
- EarlyFusionModel: 输入层拼接融合
- LateFusionModel: 输出层融合

8GB显存要点：VisionEncoder全程 torch.no_grad()，只有TextEncoder的LoRA参数参与训练。
"""

import os

# 自动检测本地是否有缓存模型，有则跳过 HuggingFace 联网检查
_HF_CACHE_DIR = os.path.expanduser("~/.cache/huggingface/hub")
if os.path.isdir(_HF_CACHE_DIR):
    _hf_subdirs = [d for d in os.listdir(_HF_CACHE_DIR) if d.startswith("models--")]
    _has_biomed_clip = any("BiomedCLIP" in d for d in _hf_subdirs)
    _has_qwen = any("Qwen" in d for d in _hf_subdirs)
    if _has_biomed_clip and _has_qwen:
        os.environ["HF_HUB_OFFLINE"] = "1"
        print("[models] 检测到本地模型缓存，已启用离线模式 (HF_HUB_OFFLINE=1)")

import torch
import torch.nn as nn
import open_clip
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

NUM_LABELS = 9  # 对应 dataset.py 中的 LABEL_COLS 数量（含 infiltration）


class VisionEncoder(nn.Module):
    """冻结的BiomedCLIP视觉编码器，仅做特征提取"""

    def __init__(self, model_name="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"):
        super().__init__()
        self.model, _, _ = open_clip.create_model_and_transforms(model_name)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        # BiomedCLIP ViT-B/16 输出特征维度通常为512，如有出入以实际打印为准
        self.output_dim = 512

    @torch.no_grad()
    def forward(self, images):
        features = self.model.encode_image(images)
        return features  # [B, 512]


def build_text_backbone(model_name="Qwen/Qwen2.5-1.5B-Instruct", use_4bit=True, lora_rank=8):
    """加载轻量LLM，4bit量化 + LoRA配置（8GB显存优化）"""
    bnb_config = None
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device_map = "auto" if use_4bit else None

    base_model = AutoModel.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map=device_map,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=not use_4bit,
    )

    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        target_modules=["q_proj", "v_proj"],  # Qwen系列常见注意力投影层命名，如报错请核对实际层名
        lora_dropout=0.05,
        bias="none",
        task_type="FEATURE_EXTRACTION",
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


class LateFusionModel(nn.Module):
    """晚期融合：图像分支和文本分支独立编码，输出层融合（显存压力较小，优先实现）

    text_pool 决定文本分支如何取句向量（关键，勿随意改动）：
      - "last" （默认，正确实现）取 attention_mask 最后一个有效位置。Qwen2 是因果解码器，
                该位置可见全部文本token，是真正的上下文句向量。
      - "first"（历史实现，语义错误）取位置0。因果掩码下位置0只能看见第一个token，
                文本分支输出几乎恒定（实测两段完全不同的报告余弦相似度=1.000000），
                模型实际退化为单模态图像分类器。仅保留用于复现历史结果。
    """

    def __init__(self, vision_encoder, text_backbone, text_hidden_dim, num_labels=NUM_LABELS,
                 text_pool="last"):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.text_backbone = text_backbone
        self.text_pool = text_pool

        self.vision_head = nn.Sequential(
            nn.Linear(vision_encoder.output_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.text_head = nn.Sequential(
            nn.Linear(text_hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        # 融合层：拼接后的图像特征+文本特征
        self.fusion_classifier = nn.Sequential(
            nn.Linear(256 * 2, 128),
            nn.ReLU(),
            nn.Linear(128, num_labels),
        )

    def forward(self, images, input_ids, attention_mask):
        img_feat = self.vision_encoder(images)  # [B, 512], 无梯度
        img_feat = self.vision_head(img_feat)  # [B, 256]

        text_out = self.text_backbone(input_ids=input_ids, attention_mask=attention_mask)
        if self.text_pool == "first":
            # 历史实现：只取第一个token（因果掩码下看不到后文，语义错误）
            text_feat = text_out.last_hidden_state[:, 0, :]
        else:
            # 正确实现：取每条样本最后一个非padding位置
            last_idx = (attention_mask.long().sum(-1) - 1).clamp(min=0)
            batch_idx = torch.arange(text_out.last_hidden_state.size(0),
                                     device=text_out.last_hidden_state.device)
            text_feat = text_out.last_hidden_state[batch_idx, last_idx, :]
        text_feat = self.text_head(text_feat.float())  # [B, 256]

        fused = torch.cat([img_feat, text_feat], dim=-1)
        logits = self.fusion_classifier(fused)
        return logits


class EarlyFusionModel(nn.Module):
    """早期融合：图像特征投影为伪token，与文本token序列拼接后共同过Transformer

    显存压力比晚期融合大，建议先跑通晚期融合再实现这个。

    vis_token_pos 决定视觉token插入位置（关键，勿随意改动）：
      - "end"  （默认，正确实现）视觉token追加在文本序列末尾。Qwen2 是因果解码器，
               位置 i 只能看见 0..i，因此末尾的视觉token可见全部文本token，真正承载
               图文融合信息，同时不改变任何文本token的位置编码。
      - "front"（历史实现，语义错误）视觉token置于首位。因果掩码下位置0只能看见自己，
               后续文本token对它零影响 → 分类头读到的只是 image_projector 的线性输出，
               等价于单模态 BiomedCLIP 分类器，与"融合"无关。仅保留用于复现历史结果，
               新实验一律使用 "end"。
    """

    def __init__(self, vision_encoder, text_backbone, text_hidden_dim, num_labels=NUM_LABELS,
                 vis_token_pos="end"):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.text_backbone = text_backbone
        self.vis_token_pos = vis_token_pos

        # 把图像特征投影到与文本embedding相同的维度，作为一个额外的"视觉token"
        self.image_projector = nn.Linear(vision_encoder.output_dim, text_hidden_dim)

        self.classifier = nn.Sequential(
            nn.Linear(text_hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_labels),
        )

    def forward(self, images, input_ids, attention_mask):
        img_feat = self.vision_encoder(images)  # [B, 512]
        img_token = self.image_projector(img_feat).unsqueeze(1)  # [B, 1, hidden]

        text_embeds = self.text_backbone.get_input_embeddings()(input_ids)  # [B, L, hidden]
        img_token = img_token.to(text_embeds.dtype)  # autocast 下对齐 dtype

        # attention_mask需要补上视觉token对应的位置(全部设为1)
        vision_mask = torch.ones(
            attention_mask.size(0), 1, dtype=attention_mask.dtype, device=attention_mask.device
        )

        if self.vis_token_pos == "front":
            # 历史实现：视觉token在首位（因果掩码下与文本隔离，语义错误）
            fused_embeds = torch.cat([img_token, text_embeds], dim=1)
            fused_mask = torch.cat([vision_mask, attention_mask], dim=1)
            position_ids = None
            pooled_idx = 0
        else:
            # 正确实现：视觉token在末尾，可见全部文本token
            fused_embeds = torch.cat([text_embeds, img_token], dim=1)  # [B, L+1, hidden]
            fused_mask = torch.cat([attention_mask, vision_mask], dim=1)
            # 显式给出位置编码：文本部分保持 0..L-1 不变（不破坏预训练位置先验），
            # 视觉token取 L。避免不同 transformers 版本对 position_ids 的默认推导差异。
            position_ids = (fused_mask.long().cumsum(-1) - 1).clamp(min=0)
            pooled_idx = -1

        out = self.text_backbone(
            inputs_embeds=fused_embeds,
            attention_mask=fused_mask,
            position_ids=position_ids,
        )
        pooled = out.last_hidden_state[:, pooled_idx, :]  # 视觉token位置的融合表示
        logits = self.classifier(pooled.float())
        return logits
