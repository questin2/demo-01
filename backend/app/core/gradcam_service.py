import io
import base64
import logging
from typing import List, Tuple, Optional

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

_gradcam_available = False
try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from pytorch_grad_cam.utils.image import show_cam_on_image
    _gradcam_available = True
except ImportError:
    logger.warning("pytorch_grad_cam 未安装，Grad-CAM 功能不可用")


LABEL_NAMES_CN = {
    "cardiomegaly": "心影增大",
    "effusion": "胸腔积液",
    "pneumonia": "肺炎",
    "infiltration": "肺浸润",
    "pneumothorax": "气胸",
    "nodule": "肺结节",
    "edema": "肺水肿",
    "atelectasis": "肺不张",
    "no_finding": "正常",
}

LABEL_COLS = [
    "cardiomegaly", "effusion", "pneumonia", "infiltration",
    "pneumothorax", "nodule", "edema", "atelectasis", "no_finding",
]


class MultiLabelOutputTarget:
    def __init__(self, category):
        self.category = category

    def __call__(self, model_output):
        if model_output.ndim == 1:
            return model_output[self.category]
        return model_output[:, self.category]


def reshape_transform_vit(tensor, height=14, width=14):
    if tensor.ndim == 3:
        result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
        result = result.transpose(2, 3).transpose(1, 2)
        return result
    return tensor


class GradCAMWrapper(torch.nn.Module):
    def __init__(self, model, input_ids, attention_mask):
        super().__init__()
        self.model = model
        self.register_buffer("input_ids", input_ids)
        self.register_buffer("attention_mask", attention_mask)

    def forward(self, images):
        logits = self.model(images, self.input_ids, self.attention_mask)
        return logits


def get_target_layer(model):
    vision_model = model.vision_encoder.model
    if hasattr(vision_model, "visual"):
        visual = vision_model.visual
        if hasattr(visual, "trunk"):
            trunk = visual.trunk
            if hasattr(trunk, "blocks"):
                return [trunk.blocks[-1].norm1]
            elif hasattr(trunk, "transformer"):
                return [trunk.transformer.resblocks[-1].ln_1]
        elif hasattr(visual, "transformer"):
            return [visual.transformer.resblocks[-1].ln_1]
    if hasattr(vision_model, "blocks"):
        return [vision_model.blocks[-1].norm1]
    raise ValueError("无法定位 Grad-CAM 目标层")


def generate_heatmap_base64(
    model,
    image_tensor: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    label_idx: int,
    device: torch.device,
) -> Optional[str]:
    """
    生成指定类别的 Grad-CAM 热力图，返回 base64 编码的 PNG 图像。
    失败时返回 None。
    """
    if not _gradcam_available:
        return None

    try:
        model.eval()
        wrapper = GradCAMWrapper(model, input_ids.unsqueeze(0), attention_mask.unsqueeze(0)).to(device)
        wrapper.eval()

        target_layers = get_target_layer(model)
        cam = GradCAM(
            model=wrapper,
            target_layers=target_layers,
            reshape_transform=reshape_transform_vit,
        )

        targets = [MultiLabelOutputTarget(label_idx)]
        input_tensor = image_tensor.unsqueeze(0).to(device)

        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        grayscale_cam = grayscale_cam[0, :]

        img_np = image_tensor.cpu().numpy().transpose(1, 2, 0)
        mean = np.array([0.48145466, 0.4578275, 0.40821073])
        std = np.array([0.26862954, 0.26130258, 0.27577711])
        img_np = img_np * std + mean
        img_np = np.clip(img_np, 0, 1)

        cam_img = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)

        pil_img = Image.fromarray(cam_img.astype(np.uint8))
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("utf-8")
        return f"data:image/png;base64,{b64}"

    except Exception as e:
        logger.warning(f"Grad-CAM 生成失败 (label_idx={label_idx}): {e}")
        return None


def generate_heatmaps_for_results(
    model,
    image_tensor: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    results: List[dict],
    device: torch.device,
    max_heatmaps: int = 5,
) -> dict:
    """
    为高置信度结果生成热力图。
    返回 {label: base64_heatmap} 字典。
    """
    heatmaps = {}
    if not _gradcam_available:
        return heatmaps

    sorted_results = sorted(results, key=lambda r: r.get("probability", 0), reverse=True)
    count = 0

    for r in sorted_results:
        label = r.get("label", "")
        prob = r.get("probability", 0)

        if label == "no_finding":
            continue
        if prob < 0.3:
            continue
        if count >= max_heatmaps:
            break

        label_idx = None
        for i, col in enumerate(LABEL_COLS):
            if col == label:
                label_idx = i
                break

        if label_idx is not None:
            heatmap = generate_heatmap_base64(
                model, image_tensor, input_ids, attention_mask, label_idx, device
            )
            if heatmap:
                heatmaps[label] = heatmap
                count += 1

    return heatmaps
