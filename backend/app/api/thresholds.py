import copy
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Dict

from ..core.config import LABEL_COLS, DEFAULT_THRESHOLDS

router = APIRouter(prefix="/api/thresholds", tags=["thresholds"])

# 运行时可覆盖的阈值表（内存中，不持久化，重启恢复默认值）
_current_thresholds: Dict[str, float] = copy.deepcopy(DEFAULT_THRESHOLDS)


class ThresholdUpdate(BaseModel):
    thresholds: Dict[str, float] = Field(
        ..., description="类别到阈值的映射，例如 {\"cardiomegaly\": 0.58}"
    )


class ThresholdResponse(BaseModel):
    thresholds: Dict[str, float]
    source: str


def _validate_thresholds(data: Dict[str, float]):
    """校验阈值数据：类别名必须在 9 类中（含 infiltration），值必须在 [0, 1]"""
    for k, v in data.items():
        if k not in LABEL_COLS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid label: '{k}'. Must be one of {LABEL_COLS}"
            )
        if not isinstance(v, (int, float)):
            raise HTTPException(
                status_code=400,
                detail=f"Threshold for '{k}' must be a number, got {type(v).__name__}"
            )
        if not (0.0 <= float(v) <= 1.0):
            raise HTTPException(
                status_code=400,
                detail=f"Threshold for '{k}' must be between 0.0 and 1.0, got {v}"
            )


@router.get("", response_model=ThresholdResponse)
async def get_thresholds():
    """获取当前运行时阈值表"""
    return ThresholdResponse(thresholds=_current_thresholds, source="runtime")


@router.post("", response_model=ThresholdResponse)
async def update_thresholds(payload: ThresholdUpdate):
    """覆盖指定类别的阈值（仅本次运行有效，重启恢复默认）"""
    _validate_thresholds(payload.thresholds)
    _current_thresholds.update(payload.thresholds)
    return ThresholdResponse(thresholds=_current_thresholds, source="runtime_override")


@router.post("/reset", response_model=ThresholdResponse)
async def reset_thresholds():
    """重置阈值表为默认值"""
    global _current_thresholds
    _current_thresholds = copy.deepcopy(DEFAULT_THRESHOLDS)
    return ThresholdResponse(thresholds=_current_thresholds, source="default")
