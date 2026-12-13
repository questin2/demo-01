"""
模型推理模块（论文第二章方法实现）

双模态融合推理流程：
1. 图像分支：BiomedCLIP ViT-B/16 编码器提取512维视觉特征（论文2.2节）
2. 文本分支：Qwen2.5-1.5B + LoRA(r=8) 编码放射学报告文本（论文2.3节）
3. 融合策略：由 FUSION_TYPE 环境变量控制
   - late (默认): 特征级拼接融合，论文实验显示AUC=0.8319（论文表13）
   - early: Token级拼接融合，将图像特征投影为伪token插入文本序列（论文2.4节）
4. 分类输出：9类多标签sigmoid概率（论文3.1节疾病类别定义）

阈值优化：各类别独立阈值基于验证集F1最大化搜索（论文表15），
         由 thresholds API 运行时管理，推理层仅输出原始概率。
"""

import logging
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "files"))

import io
import torch
from PIL import Image

from dataset import get_image_transform, LABEL_COLS
from .config import DEVICE, FUSION_TYPE, MODEL_PATH

logger = logging.getLogger(__name__)

# 无文本输入时的默认提示（论文3.2节数据集描述：IU X-Ray报告中Findings字段可能为空）
_DEFAULT_TEXT = "No findings provided in the radiology report."


def get_model_info() -> dict:
    """
    返回当前加载模型的元数据信息（供API暴露，论文第五章系统设计）。

    Returns:
        包含融合策略、模型路径、类别列表等信息的字典
    """
    return {
        "fusion_type": FUSION_TYPE,
        "fusion_description": _get_fusion_description(),
        "model_path": MODEL_PATH,
        "num_labels": len(LABEL_COLS),
        "label_cols": LABEL_COLS,
        "image_encoder": "BiomedCLIP ViT-B/16 (frozen)",
        "text_encoder": "Qwen2.5-1.5B-Instruct + LoRA(r=8)",
        "image_size": 224,
        "max_text_length": 192,
    }


def _get_fusion_description() -> str:
    """根据 FUSION_TYPE 返回融合策略描述"""
    if FUSION_TYPE == "early":
        return (
            "早期融合 (Early Fusion): 图像特征投影为伪token，"
            "与文本token序列拼接后共同过Transformer编码器（论文2.4节, 公式2-13~2-15）"
        )
    return (
        "晚期融合 (Late Fusion): 图像和文本分支独立编码，"
        "输出层特征拼接后过分类器（论文2.4节, 公式2-10~2-12）"
    )


def _prepare_inputs(image_bytes: bytes, findings_text: str = ""):
    """
    准备双模态模型输入（论文第二章方法）。

    图像预处理：Resize(224) + Normalize(BiomedCLIP统计量)
    文本预处理：tokenizer编码 + padding至max_length=192

    Args:
        image_bytes: 图像文件的二进制内容
        findings_text: 放射学报告Findings字段文本（可为空）

    Returns:
        model, tokenizer, image_tensor, input_ids, attention_mask, device
    """
    from .model_loader import get_model

    model, tokenizer = get_model()
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    transform = get_image_transform(image_size=224, train=False)
    image_tensor = transform(image)

    if not findings_text or not findings_text.strip():
        findings_text = _DEFAULT_TEXT

    tokenized = tokenizer(
        findings_text,
        padding="max_length",
        truncation=True,
        max_length=192,
        return_tensors="pt",
    )
    input_ids = tokenized["input_ids"].squeeze(0)
    attention_mask = tokenized["attention_mask"].squeeze(0)

    return model, tokenizer, image_tensor, input_ids, attention_mask, device


def predict_image(image_bytes: bytes, findings_text: str = "") -> list:
    """
    对单张 X 光图像进行多标签分类推理（论文第四章实验方法）。

    推理流程：
    1. 图像预处理：Resize(224×224) + BiomedCLIP标准化
    2. 文本编码：tokenizer编码报告文本，padding至192 tokens
    3. 双模态前向传播：根据 FUSION_TYPE 选择 Early/Late Fusion
    4. 输出：sigmoid概率 → 9类疾病标签

    注意：本函数仅返回原始概率，阈值判定由上层API根据
          论文表15的各类别最优阈值完成（见 diagnosis.py）。

    Args:
        image_bytes: 图像文件的二进制内容（JPEG/PNG）
        findings_text: 放射学报告Findings字段文本（空字符串使用默认提示）

    Returns:
        每个类别的概率列表，格式 [{"label": str, "probability": float}, ...]
        概率值保留4位小数，范围为[0, 1]

    Raises:
        RuntimeError: 当模型未加载或推理失败时抛出
    """
    try:
        model, tokenizer, image_tensor, input_ids, attention_mask, device = _prepare_inputs(
            image_bytes, findings_text
        )

        with torch.no_grad():
            images_batch = image_tensor.unsqueeze(0).to(device)
            input_ids_batch = input_ids.unsqueeze(0).to(device)
            attention_mask_batch = attention_mask.unsqueeze(0).to(device)

            logits = model(images_batch, input_ids_batch, attention_mask_batch)
            probs = torch.sigmoid(logits).cpu().numpy()[0]

        results = []
        for i, label in enumerate(LABEL_COLS):
            results.append({
                "label": label,
                "probability": round(float(probs[i]), 4),
            })
        return results

    except FileNotFoundError as e:
        logger.error("模型文件缺失: %s", e)
        raise RuntimeError("模型服务不可用：模型文件未找到") from e
    except RuntimeError as e:
        logger.error("推理失败: %s", e)
        raise
    except Exception as e:
        logger.error("推理异常: %s", e, exc_info=True)
        raise RuntimeError(f"模型推理失败: {e}") from e


def predict_with_details(image_bytes: bytes, findings_text: str = "") -> dict:
    """
    带详细信息的推理，返回概率结果 + 模型中间张量（用于Grad-CAM热力图生成）。

    与 predict_image 的区别：
    - 额外返回 model、image_tensor、input_ids、attention_mask、device
    - 返回 fusion_type 和 model_info 元数据
    - 供 diagnosis.py 的 generate_heatmap 选项使用（论文4.5节可解释性分析）

    Grad-CAM目标层：BiomedCLIP ViT-B/16 最后一层Transformer Block的LayerNorm
    （见 gradcam_service.py 的 get_target_layer 函数）

    Args:
        image_bytes: 图像文件的二进制内容（JPEG/PNG）
        findings_text: 放射学报告Findings字段文本

    Returns:
        dict 包含:
        - results: 概率列表 [{"label", "probability"}, ...]
        - model: 加载的模型实例（用于Grad-CAM）
        - image_tensor: 预处理后的图像张量 [3, 224, 224]
        - input_ids: 文本token IDs [192]
        - attention_mask: 注意力掩码 [192]
        - device: 推理设备
        - fusion_type: 当前融合策略 ("early" 或 "late")
        - model_info: 模型元数据字典
    """
    try:
        model, tokenizer, image_tensor, input_ids, attention_mask, device = _prepare_inputs(
            image_bytes, findings_text
        )

        with torch.no_grad():
            images_batch = image_tensor.unsqueeze(0).to(device)
            input_ids_batch = input_ids.unsqueeze(0).to(device)
            attention_mask_batch = attention_mask.unsqueeze(0).to(device)

            logits = model(images_batch, input_ids_batch, attention_mask_batch)
            probs = torch.sigmoid(logits).cpu().numpy()[0]

        results = []
        for i, label in enumerate(LABEL_COLS):
            results.append({
                "label": label,
                "probability": round(float(probs[i]), 4),
            })

        return {
            "results": results,
            "model": model,
            "image_tensor": image_tensor,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "device": device,
            "fusion_type": FUSION_TYPE,
            "model_info": get_model_info(),
        }

    except FileNotFoundError as e:
        logger.error("模型文件缺失: %s", e)
        raise RuntimeError("模型服务不可用：模型文件未找到") from e
    except RuntimeError as e:
        logger.error("推理失败: %s", e)
        raise
    except Exception as e:
        logger.error("推理异常: %s", e, exc_info=True)
        raise RuntimeError(f"模型推理失败: {e}") from e
