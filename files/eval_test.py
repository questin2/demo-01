"""用训练脚本的方式评估测试集

用法:
  # 晚期融合（默认，与旧版行为一致）
  python files/eval_test.py --fusion_type late --text_pool last \
      --output_dir outputs/late_fusion_v4/focal_auc_15ep

  # 早期融合（需指定视觉 token 位置）
  python files/eval_test.py --fusion_type early --vis_token_pos end \
      --output_dir outputs/early_fusion_v4/focal_auc_15ep
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import json

import torch
from torch.utils.data import DataLoader

from train_v2 import evaluate_full
from dataset import CXRMultimodalDataset, LABEL_COLS
from models import VisionEncoder, LateFusionModel, EarlyFusionModel, build_text_backbone


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--output_dir", type=str, default="outputs/late_fusion_v3/focal_auc_15ep")
    p.add_argument("--ckpt", type=str, default="best_model_auc.pt",
                   help="output_dir 下的权重文件名")
    p.add_argument("--fusion_type", type=str, choices=["early", "late"], default="late")
    p.add_argument("--text_pool", type=str, choices=["last", "first"], default="last",
                   help="晚期融合文本池化方式")
    p.add_argument("--vis_token_pos", type=str, choices=["end", "front"], default="end",
                   help="早期融合视觉 token 位置")
    p.add_argument("--text_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=2)
    return p.parse_args()


def build_model(args, device):
    vision_encoder = VisionEncoder().to(device)
    text_backbone, tokenizer = build_text_backbone(
        model_name=args.text_model, use_4bit=True, lora_rank=args.lora_rank
    )
    hidden = text_backbone.config.hidden_size
    if args.fusion_type == "late":
        model = LateFusionModel(
            vision_encoder, text_backbone, hidden, text_pool=args.text_pool
        ).to(device)
    else:
        model = EarlyFusionModel(
            vision_encoder, text_backbone, hidden, vis_token_pos=args.vis_token_pos
        ).to(device)
    return model, tokenizer


def load_weights(model, path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    try:
        model.load_state_dict(state, strict=True)
        print("严格加载成功")
    except RuntimeError as e:
        print(f"严格加载失败: {str(e)[:300]}")
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"宽松加载: missing={len(missing)} unexpected={len(unexpected)}")
        if missing:
            print(f"  missing 示例: {missing[:5]}")
        if unexpected:
            print(f"  unexpected 示例: {unexpected[:5]}")


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    model, tokenizer = build_model(args, device)

    best_model_path = os.path.join(args.output_dir, args.ckpt)
    if not os.path.exists(best_model_path):
        raise FileNotFoundError(f"权重不存在: {best_model_path}")
    load_weights(model, best_model_path, device)
    print(f"模型加载自: {best_model_path}")
    print(f"融合类型: {args.fusion_type}"
          + (f" (text_pool={args.text_pool})" if args.fusion_type == "late"
             else f" (vis_token_pos={args.vis_token_pos})"))

    test_dataset = CXRMultimodalDataset(
        os.path.join(args.data_dir, "test.csv"), tokenizer, train=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    print(f"测试集样本数: {len(test_dataset)}")

    model.eval()
    print("\n测试集评估：")
    test_metrics = evaluate_full(model, test_loader, device, fusion_type=args.fusion_type)

    print("\n=== 测试集结果 ===")
    per_class = test_metrics.get("per_class", test_metrics)
    for col in LABEL_COLS:
        metrics = per_class.get(col, {})
        print(f"  {col:<15} AUC={metrics.get('AUC', 0):.4f}  F1={metrics.get('F1', 0):.4f}")

    print(f"\n  Macro AUC: {test_metrics.get('macro_avg', {}).get('AUC', 0):.4f}")
    print(f"  Macro F1: {test_metrics.get('macro_avg', {}).get('F1', 0):.4f}")
    print(f"  Micro F1: {test_metrics.get('micro_avg', {}).get('F1', 0):.4f}")

    result_path = os.path.join(args.output_dir, "test_eval_results.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2, ensure_ascii=False)
    print(f"\n结果保存至: {result_path}")


if __name__ == "__main__":
    main()
