import sys
import logging
from pathlib import Path

# 将 files/ 加入 Python 路径，以便复用模型和预处理逻辑
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "files"))

import torch
from typing import Tuple

from models import VisionEncoder, build_text_backbone, LateFusionModel, EarlyFusionModel
from .config import MODEL_PATH, TEXT_MODEL, LORA_RANK, FUSION_TYPE, DEVICE

logger = logging.getLogger(__name__)

_model_instance = None
_tokenizer_instance = None


def get_model() -> Tuple[torch.nn.Module, object]:
    """
    单例加载模型和 tokenizer。
    根据 FUSION_TYPE 环境变量选择 Early Fusion 或 Late Fusion 模型。
    PyTorch 模型 forward 无状态，多线程并发调用安全。
    """
    global _model_instance, _tokenizer_instance
    if _model_instance is not None and _tokenizer_instance is not None:
        return _model_instance, _tokenizer_instance

    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    use_4bit = torch.cuda.is_available()
    logger.info("正在加载模型: %s", MODEL_PATH)
    logger.info("设备: %s", device)
    logger.info("4-bit量化: %s", use_4bit)
    logger.info("融合策略: %s", FUSION_TYPE)

    vision_encoder = VisionEncoder().to(device)
    text_backbone, tokenizer = build_text_backbone(TEXT_MODEL, use_4bit=use_4bit, lora_rank=LORA_RANK)
    text_hidden_dim = text_backbone.config.hidden_size

    if FUSION_TYPE == "early":
        model = EarlyFusionModel(vision_encoder, text_backbone, text_hidden_dim).to(device)
        logger.info("使用早期融合模型 (Early Fusion): Token级拼接融合")
    else:
        model = LateFusionModel(vision_encoder, text_backbone, text_hidden_dim).to(device)
        logger.info("使用晚期融合模型 (Late Fusion): 特征级拼接融合")

    if Path(MODEL_PATH).exists():
        checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        # 4-bit 量化权重（bitsandbytes）在 checkpoint 中以 uint8 扁平存储，
        # 无法通过 load_state_dict 直接恢复。只加载 LoRA 适配器和自定义分类层。
        model_state = model.state_dict()
        filtered = {}
        skipped = 0
        for key, val in state_dict.items():
            if key in model_state:
                if hasattr(val, 'shape') and hasattr(model_state[key], 'shape') and val.shape == model_state[key].shape:
                    filtered[key] = val
                else:
                    skipped += 1
            else:
                skipped += 1
        model.load_state_dict(filtered, strict=False)
        logger.info("模型权重加载成功（加载 %d 项，跳过 %d 项量化基座权重）", len(filtered), skipped)
    else:
        logger.error("模型文件不存在: %s", MODEL_PATH)
        raise FileNotFoundError(f"模型文件不存在: {MODEL_PATH}")

    model.eval()
    _model_instance = model
    _tokenizer_instance = tokenizer
    return model, tokenizer
