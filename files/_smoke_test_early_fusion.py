"""早期融合修复的有效性验证（不需要数据集，约 1-2 分钟）

验证三件事：
1. 旧实现 vis_token_pos="front"：换一段完全不同的报告文本，输出 logits 是否变化？
   —— 若不变，证明因果掩码下位置0与文本隔离，分类头只读了图像投影。
2. 新实现 vis_token_pos="end"：同样换文本，logits 是否变化？—— 应变。
3. 梯度是否真的流到 image_projector。—— 应有非零梯度。
"""
import torch
from models import VisionEncoder, build_text_backbone, EarlyFusionModel

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TEXT_A = "The cardiomediastinal silhouette is enlarged. Bilateral pleural effusions are present."
TEXT_B = "The lungs are clear without focal consolidation, effusion, or pneumothorax."


def main():
    print(f"device={DEV}")
    vision_encoder = VisionEncoder().to(DEV)
    text_backbone, tokenizer = build_text_backbone(use_4bit=True, lora_rank=8)
    hidden = text_backbone.config.hidden_size

    enc = tokenizer([TEXT_A, TEXT_B], padding=True, truncation=True, max_length=192, return_tensors="pt")
    input_ids = enc["input_ids"].to(DEV)
    attn = enc["attention_mask"].to(DEV)

    torch.manual_seed(0)
    images = torch.randn(1, 3, 224, 224, device=DEV).repeat(2, 1, 1, 1)  # 同一张图，仅文本不同

    results = {}
    for pos in ["front", "end"]:
        model = EarlyFusionModel(vision_encoder, text_backbone, hidden, vis_token_pos=pos).to(DEV)
        model.eval()
        with torch.no_grad():
            logits = model(images, input_ids, attn).float()
        diff = (logits[0] - logits[1]).abs().max().item()
        results[pos] = diff
        print(f"\n[{pos}] logits shape={tuple(logits.shape)}")
        print(f"[{pos}] 文本A vs 文本B 的 logits 最大差异 = {diff:.6e}")

    # 梯度检查（end 模式）
    model = EarlyFusionModel(vision_encoder, text_backbone, hidden, vis_token_pos="end").to(DEV)
    model.train()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(images, input_ids, attn)
        loss = out.float().sum()
    loss.backward()
    proj_grad = model.image_projector.weight.grad
    head_grad = model.classifier[0].weight.grad
    grad_ok = proj_grad is not None and torch.isfinite(proj_grad).all() and proj_grad.abs().sum() > 0
    print(f"\n[grad] image_projector.grad 非零且有限: {grad_ok} "
          f"(sum|g|={proj_grad.abs().sum().item():.3e})")
    print(f"[grad] classifier[0].grad 非空: {head_grad is not None and head_grad.abs().sum() > 0}")

    print("\n" + "=" * 62)
    verdict_front = "文本完全被忽略（证实旧实现 bug）" if results["front"] < 1e-5 else "文本有影响"
    verdict_end = "文本参与融合（修复生效）" if results["end"] > 1e-3 else "文本仍被忽略（修复失败）"
    print(f'vis_token_pos="front" → {verdict_front}')
    print(f'vis_token_pos="end"   → {verdict_end}')
    print("=" * 62)
    ok = results["front"] < 1e-5 and results["end"] > 1e-3 and grad_ok
    print("总体判定:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
