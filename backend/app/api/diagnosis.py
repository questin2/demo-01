import logging
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any

from ..core.inference import predict_image, predict_with_details, get_model_info
from ..core.config import DEFAULT_THRESHOLDS
from .thresholds import _current_thresholds
from ..llm.client_factory import llm_client
from ..core.image_quality import assess_image_quality
from ..core.gradcam_service import generate_heatmaps_for_results

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/diagnosis", tags=["diagnosis"])

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

HIGH_RISK_THRESHOLD = 0.80  # 高风险阈值：>=80%
SUSPECTED_THRESHOLD = 0.50  # 疑似阈值：50%-80%
LOW_CONFIDENCE_THRESHOLD = 0.50  # 低于50%直接忽略，不在报告中提及


def get_risk_level(probability: float, disease_label: str) -> str:
    """根据概率返回风险等级"""
    if disease_label == "no_finding":
        return "normal" if probability >= 0.7 else "indeterminate"
    if probability >= HIGH_RISK_THRESHOLD:
        return "high_risk"
    elif probability >= SUSPECTED_THRESHOLD:
        return "suspected"
    else:
        return "low_confidence"


def _validate_image_file(file: UploadFile) -> None:
    """验证上传文件是否为有效的 X 光图像"""
    content_type_valid = file.content_type in ALLOWED_CONTENT_TYPES
    
    if not content_type_valid:
        try:
            file.file.seek(0)
            header = file.file.read(8)
            file.file.seek(0)
            
            is_jpeg = header.startswith(b"\xff\xd8\xff")
            is_png = header.startswith(b"\x89PNG\r\n\x1a\n")
            
            if not (is_jpeg or is_png):
                raise HTTPException(
                    status_code=400,
                    detail="仅支持 JPEG/PNG 格式的图像文件"
                )
        except Exception:
            raise HTTPException(
                status_code=400,
                detail="仅支持 JPEG/PNG 格式的图像文件"
            )


class ImageQuality(BaseModel):
    score: int
    level: str
    issues: List[str] = []
    reliable: bool
    details: Dict[str, Any] = {}


class DiagnosisResult(BaseModel):
    label: str
    probability: float
    threshold: float
    is_positive: bool
    risk_level: str = ""
    explanation: str = ""
    heatmap: Optional[str] = None


class DiagnosisResponse(BaseModel):
    results: List[DiagnosisResult]
    positive_count: int = 0
    summary: str = ""
    image_quality: Optional[ImageQuality] = None
    fusion_type: str = ""
    model_info: Optional[Dict[str, Any]] = None
    disclaimer: str = "本系统仅供学术研究/毕业设计演示使用，预测结果不能作为临床诊断依据。请务必前往正规医疗机构，由专业医师进行诊断和治疗。"


@router.post("/predict", response_model=DiagnosisResponse)
async def predict(
    file: UploadFile = File(..., description="胸部X光图像 (jpg/png)"),
    findings: Optional[str] = Form(None, description="可选的临床发现文本"),
    use_ai: Optional[bool] = Form(True, description="是否使用AI生成解释"),
    generate_heatmap: Optional[bool] = Form(False, description="是否生成Grad-CAM热力图（较慢）"),
):
    """
    上传 X 光图像，返回 9 类胸部异常的多标签预测结果。

    诊断逻辑说明（论文第四章 + 项目约束规则）：
    1. 疾病标签（cardiomegaly, effusion, pneumonia, infiltration, pneumothorax,
       nodule, edema, atelectasis）独立判定，达到阈值即判定为阳性
    2. 正常标签（no_finding）与疾病标签互斥：
       - 若任何疾病标签判定为阳性，则 no_finding 强制为阴性
       - 若所有疾病标签均为阴性，则 no_finding 的阳性判定阈值提高至 0.7

    风险分层（医学护栏规则）：
    - 高风险（high_risk）：概率 >= 80%，列为主要阳性发现
    - 疑似（suspected）：概率在 50%-80% 之间，列为非特异性表现（含假阳性说明）
    - 低置信度（low_confidence）：概率 < 50%，不在报告中提及

    AI辅助诊断：
    - 为高风险和疑似结果生成专业医学解释
    - 生成结构化诊断报告总结（含严格医学护栏）
    - 正常结果在整体评估中前置展示

    融合策略：
    - 返回 fusion_type 字段标识当前使用的融合策略（early/late）
    - 返回 model_info 字段包含模型架构详细信息
    """
    _validate_image_file(file)

    image_bytes = await file.read()
    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"文件大小超过限制（最大 {MAX_FILE_SIZE // (1024 * 1024)}MB）"
        )

    # 验证 magic bytes
    if not (
        image_bytes.startswith(b"\xff\xd8\xff") or  # JPEG
        image_bytes.startswith(b"\x89PNG\r\n\x1a\n")  # PNG
    ):
        raise HTTPException(status_code=400, detail="文件不是有效的 JPEG 或 PNG 图像")

    image_quality = assess_image_quality(image_bytes)

    try:
        if generate_heatmap:
            detail = predict_with_details(image_bytes, findings or "")
            probs = detail["results"]
        else:
            probs = predict_image(image_bytes, findings or "")
    except RuntimeError as e:
        logger.error("推理失败: %s", e)
        raise HTTPException(status_code=503, detail=str(e))

    results = []
    disease_results = []

    for item in probs:
        label = item["label"]
        prob = item["probability"]
        thresh = _current_thresholds.get(label, 0.5)

        if label == "no_finding":
            no_finding_prob = prob
            no_finding_base_thresh = thresh
        else:
            is_positive = prob >= thresh
            disease_results.append(is_positive)
            risk = get_risk_level(prob, label)
            results.append(DiagnosisResult(
                label=label,
                probability=prob,
                threshold=thresh,
                is_positive=is_positive,
                risk_level=risk,
            ))

    has_positive_disease = any(disease_results)

    if has_positive_disease:
        no_finding_is_positive = False
        no_finding_effective_thresh = no_finding_base_thresh
        no_finding_risk = "normal" if no_finding_prob >= 0.7 else "indeterminate"
    else:
        no_finding_effective_thresh = max(no_finding_base_thresh, 0.7)
        no_finding_is_positive = no_finding_prob >= no_finding_effective_thresh
        no_finding_risk = "normal" if no_finding_is_positive else "indeterminate"

    results.append(DiagnosisResult(
        label="no_finding",
        probability=no_finding_prob,
        threshold=no_finding_effective_thresh,
        is_positive=no_finding_is_positive,
        risk_level=no_finding_risk,
    ))

    results.sort(key=lambda x: (x.label != "no_finding", -x.probability))

    # 计算阳性类别总数
    positive_count = sum(1 for r in results if r.is_positive and r.label != "no_finding")

    # 生成 Grad-CAM 热力图（仅在请求时生成）
    if generate_heatmap:
        try:
            heatmaps = generate_heatmaps_for_results(
                detail["model"],
                detail["image_tensor"],
                detail["input_ids"],
                detail["attention_mask"],
                [r.model_dump() for r in results if r.label != "no_finding"],
                detail["device"],
                max_heatmaps=5,
            )
            for r in results:
                if r.label in heatmaps:
                    r.heatmap = heatmaps[r.label]
        except Exception as e:
            logger.warning(f"热力图生成失败: {e}")

    summary = ""
    if use_ai:
        # 仅为高风险和疑似结果生成解释，低置信度 (<50%) 不生成解释
        explainable_results = [r for r in results if r.risk_level in ("high_risk", "suspected")]
        for result in explainable_results:
            explanation = await llm_client.explain(
                result.label,
                result.probability,
                findings or "",
                result.risk_level
            )
            result.explanation = explanation

        # 硬过滤：传递给 summarize 时只包含 >=50% 的疾病结果和正常评估
        # 低于50%的结果不在AI报告中提及，避免引发不必要焦虑
        filtered_for_summary = []
        for r in results:
            if r.label == "no_finding":
                filtered_for_summary.append({
                    "label": r.label,
                    "probability": r.probability,
                    "is_positive": r.is_positive,
                    "risk_level": r.risk_level,
                })
            elif r.probability >= 0.50:
                filtered_for_summary.append({
                    "label": r.label,
                    "probability": r.probability,
                    "is_positive": r.is_positive,
                    "risk_level": r.risk_level,
                })

        # 传递图像质量信息给 LLM，以便在报告中体现
        summary = await llm_client.summarize(
            filtered_for_summary,
            image_quality=image_quality,
        )

    return DiagnosisResponse(
        results=results,
        positive_count=positive_count,
        summary=summary,
        image_quality=ImageQuality(**image_quality) if image_quality else None,
        fusion_type=get_model_info()["fusion_type"],
        model_info=get_model_info(),
    )
