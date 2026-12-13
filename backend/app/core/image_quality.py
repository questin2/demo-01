import io
import logging
from typing import Dict, Any
from PIL import Image, ImageStat

logger = logging.getLogger(__name__)


def assess_image_quality(image_bytes: bytes) -> Dict[str, Any]:
    """
    简易胸片质量评估：
    - 曝光度（平均亮度）
    - 对比度（标准差）
    - 图像尺寸（是否足够大）
    - 是否为灰度图

    返回质量评分和提示信息。
    """
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        width, height = img.size

        stat = ImageStat.Stat(img)
        r_mean, g_mean, b_mean = stat.mean
        r_std, g_std, b_std = stat.stddev

        avg_brightness = (r_mean + g_mean + b_mean) / 3
        avg_contrast = (r_std + g_std + b_std) / 3

        is_grayscale = abs(r_mean - g_mean) < 5 and abs(g_mean - b_mean) < 5

        issues = []
        score = 100

        if avg_brightness < 30:
            issues.append("图像偏暗（曝光不足），可能影响模型判读准确性")
            score -= 20
        elif avg_brightness > 220:
            issues.append("图像过亮（曝光过度），可能影响模型判读准确性")
            score -= 20

        if avg_contrast < 20:
            issues.append("图像对比度偏低，细节可能不清晰")
            score -= 15

        if width < 256 or height < 256:
            issues.append("图像分辨率较低，可能影响小病灶检出")
            score -= 15

        if not is_grayscale:
            issues.append("图像为彩色，非标准灰度胸片")
            score -= 10

        if score >= 85:
            quality_level = "良好"
        elif score >= 65:
            quality_level = "一般"
        else:
            quality_level = "较差"

        return {
            "score": score,
            "level": quality_level,
            "issues": issues,
            "details": {
                "width": width,
                "height": height,
                "avg_brightness": round(avg_brightness, 1),
                "avg_contrast": round(avg_contrast, 1),
                "is_grayscale": is_grayscale,
            },
            "reliable": score >= 65,
        }

    except Exception as e:
        logger.warning(f"图像质量评估失败: {e}")
        return {
            "score": 0,
            "level": "未知",
            "issues": ["图像质量评估失败"],
            "details": {},
            "reliable": True,
        }
