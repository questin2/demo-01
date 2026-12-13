"""查看checkpoint结构"""
import torch

best_model_path = r"d:\毕业论文\outputs\late_fusion_v3\focal_auc_15ep\best_model_auc.pt"
checkpoint = torch.load(best_model_path, map_location="cpu", weights_only=False)

print("Checkpoint keys:", list(checkpoint.keys()))
print()

for k, v in checkpoint.items():
    if isinstance(v, torch.Tensor):
        print(f"  {k}: shape={v.shape}, dtype={v.dtype}")
    else:
        print(f"  {k}: {type(v).__name__}")
