import json
import os
from typing import Dict, Any, Optional
from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(prefix="/api/model", tags=["model"])

EVAL_RESULTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "..", "outputs", "late_fusion_v3", "focal_auc_15ep", "test_eval_results.json"
)

# 论文第四章实验结果（表13: 融合策略对比，表14: 损失函数对比）
THESIS_EARLY_FUSION_AUC = 0.7791
THESIS_LATE_FUSION_AUC = 0.8319
THESIS_LATE_FUSION_F1 = 0.1503
THESIS_LATE_FUSION_ACCURACY = 0.9228
THESIS_INFERENCE_LATENCY_MS = 120.82
THESIS_GPU_MEMORY_MB = 3680


class ModelMetrics(BaseModel):
    macro_f1: float = 0.0
    micro_f1: float = 0.0
    macro_auc: float = 0.0
    accuracy: float = 0.0
    num_samples: int = 0
    latency_ms: float = 0.0
    gpu_memory_mb: float = 0.0
    per_class: Dict[str, Dict[str, float]] = {}
    validation_source: str = ""


class ModelInfo(BaseModel):
    name: str
    description: str
    value: float


class ModelPerformanceResponse(BaseModel):
    current: ModelMetrics
    comparisons: list[ModelInfo] = []


def _load_eval_results() -> Optional[Dict[str, Any]]:
    """加载测试评估结果"""
    try:
        if os.path.exists(EVAL_RESULTS_PATH):
            with open(EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return None


@router.get("/performance", response_model=ModelPerformanceResponse)
async def get_model_performance():
    """获取模型性能指标（从测试评估结果中读取）"""
    eval_data = _load_eval_results()

    if eval_data:
        metrics = eval_data.get("metrics", {})
        macro = metrics.get("macro_avg", {})
        micro = metrics.get("micro_avg", {})
        per_class = metrics.get("per_class", {})

        current_metrics = ModelMetrics(
            macro_f1=round(macro.get("F1", THESIS_LATE_FUSION_F1), 4),
            micro_f1=round(micro.get("F1", 0), 4),
            macro_auc=round(macro.get("AUC", THESIS_LATE_FUSION_AUC), 4),
            accuracy=round(micro.get("Accuracy", THESIS_LATE_FUSION_ACCURACY), 4),
            num_samples=eval_data.get("num_samples", 1018),
            latency_ms=round(eval_data.get("latency_ms_per_sample", THESIS_INFERENCE_LATENCY_MS), 2),
            gpu_memory_mb=round(eval_data.get("gpu_memory_mb", THESIS_GPU_MEMORY_MB), 0),
            per_class={k: v for k, v in per_class.items()},
            validation_source="IU X-Ray测试集 (n=1018), Exp-3: Focal Loss + AUC优化",
        )
    else:
        # 论文第四章实验结果（测试集 n=1018）
        current_metrics = ModelMetrics(
            macro_f1=THESIS_LATE_FUSION_F1,
            macro_auc=THESIS_LATE_FUSION_AUC,
            accuracy=THESIS_LATE_FUSION_ACCURACY,
            num_samples=1018,
            latency_ms=THESIS_INFERENCE_LATENCY_MS,
            gpu_memory_mb=THESIS_GPU_MEMORY_MB,
            validation_source="IU X-Ray测试集 (n=1018), Exp-3: Focal Loss + AUC优化",
        )

    # 论文表13: 融合策略对比 + 表14: 损失函数对比
    comparisons = [
        ModelInfo(name="Early Fusion", description="Token级拼接融合 (验证集AUC)",
                  value=THESIS_EARLY_FUSION_AUC),
        ModelInfo(name="Late Fusion (BCE)", description="BCE基线 (Exp-1)",
                  value=0.7926),
        ModelInfo(name="Late Fusion (pos_weight)", description="pos_weight BCE + 阈值优化 (Exp-2)",
                  value=0.8145),
        ModelInfo(name="Late Fusion (Focal+AUC)", description="Focal Loss + AUC优化 (Exp-3, 当前方案)",
                  value=THESIS_LATE_FUSION_AUC),
    ]

    return ModelPerformanceResponse(
        current=current_metrics,
        comparisons=comparisons
    )
