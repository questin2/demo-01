"""诊断：晚期融合模型的文本分支是否真的在工作？

晚期融合取 text_out.last_hidden_state[:, 0, :] 作为句向量。Qwen2 是因果解码器，
位置 0 只能看见第一个 token，因此这个"句向量"只编码了报告的第一个词。

本脚本用已训练的 Exp-3 权重做三组对照（同一张图 / 同一段文本交替）：
  A. 同图 + 两段完全不同的报告 → logits 变化量（文本影响力）
  B. 同文本 + 两张完全不同的图 → logits 变化量（图像影响力）
  C. 直接测量文本分支输出的特征差异
"""
import os
import torch
import torch.nn as nn

from models import VisionEncoder, build_text_backbone, LateFusionModel

CKPT = "outputs/late_fusion_v3/focal_auc_15ep/best_model_auc.pt"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TEXT_A = "The cardiomediastinal silhouette is markedly enlarged. Bilateral pleural effusions and " \
         "bilateral lower lobe atelectasis are present."
TEXT_B = "The lungs are clear. No focal consolidation, pleural effusion, or pneumothorax is identified."


def main():
    print(f"device={DEV}")
    vision_encoder = VisionEncoder().to(DEV)
    text_backbone, tokenizer = build_text_backbone(use_4bit=True, lora_rank=8)
    hidden = text_backbone.config.hidden_size

    ckpt = torch.load(CKPT, map_location=DEV, weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    # Exp-3 权重保存于 infiltration 标签加入之前，输出维度为 8
    n_out = sd["fusion_classifier.2.weight"].shape[0]
    print(f"checkpoint 输出维度: {n_out}")
    model = LateFusionModel(vision_encoder, text_backbone, hidden, num_labels=n_out).to(DEV)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"加载权重: {CKPT}")
    print(f"  missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()

    enc = tokenizer([TEXT_A, TEXT_B], padding="max_length", truncation=True,
                    max_length=192, return_tensors="pt")
    print(f"\n两段文本的首 token: {enc['input_ids'][0,0].item()} / {enc['input_ids'][1,0].item()}")

    torch.manual_seed(0)
    img1 = torch.randn(1, 3, 224, 224, device=DEV)
    img2 = torch.randn(1, 3, 224, 224, device=DEV)

    def logits_of(img, ids, am):
        with torch.no_grad():
            return model(img, ids, am).float()

    # A. 同一张图（重复两次），换文本
    ids2 = enc["input_ids"].to(DEV)
    am2 = enc["attention_mask"].to(DEV)
    img_same = img1.repeat(2, 1, 1, 1)
    la = logits_of(img_same, ids2, am2)
    d_text = (la[0] - la[1]).abs().max().item()

    # B. 同一段文本（重复两次），换图
    ids_same = ids2[0:1].repeat(2, 1)
    am_same = am2[0:1].repeat(2, 1)
    img_diff = torch.cat([img1, img2], dim=0)
    lb = logits_of(img_diff, ids_same, am_same)
    d_img = (lb[0] - lb[1]).abs().max().item()

    # C. 文本分支特征差异
    with torch.no_grad():
        out = text_backbone(input_ids=ids2, attention_mask=am2)
        tf = out.last_hidden_state[:, 0, :].float()
        cos = torch.nn.functional.cosine_similarity(tf[0], tf[1], dim=0).item()

    print("\n" + "=" * 64)
    print(f"A. 同图 + 两段完全不同的报告 → logits 最大变化 = {d_text:.6e}")
    print(f"B. 同文本 + 两张完全不同的图   → logits 最大变化 = {d_img:.6e}")
    print(f"C. 文本分支（位置0）两段文本的余弦相似度 = {cos:.6f}")
    print(f"   文本/图像 影响力比 = {d_text / max(d_img, 1e-9) * 100:.2f}%")
    print("=" * 64)
    if d_text < d_img * 0.05:
        print("判定: 文本分支近乎失效 —— 该模型的 AUC 实质是【单模态图像】性能")
    else:
        print("判定: 文本分支有效参与")


if __name__ == "__main__":
    main()
