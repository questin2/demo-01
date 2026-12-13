import os
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FILES_DIR = PROJECT_ROOT / "files"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

MODEL_PATH = os.getenv("MODEL_PATH", str(OUTPUTS_DIR / "late_fusion_v3" / "focal_auc_15ep" / "best_model_auc.pt"))
THRESHOLD_PATH = os.getenv("THRESHOLD_PATH", str(OUTPUTS_DIR / "late_fusion_v3" / "focal_auc_15ep" / "app_thresholds.json"))
TEXT_MODEL = os.getenv("TEXT_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
LORA_RANK = int(os.getenv("LORA_RANK", "8"))
FUSION_TYPE = os.getenv("FUSION_TYPE", "late")
DEVICE = os.getenv("DEVICE", "cuda")

LABEL_COLS: List[str] = [
    "cardiomegaly", "effusion", "pneumonia", "infiltration",
    "pneumothorax", "nodule", "edema", "atelectasis", "no_finding",
]

# 默认阈值：基于验证集 F1-score 最大化搜索（论文表15）
# 各类别最优阈值差异源于Bayes决策理论：
# - 罕见类（如气胸0.8%阳性）最优阈值偏高，因假阳性代价较高
# - 常见类（如正常71.7%阳性）最优阈值接近0.5，因先验对称
# 5折交叉验证显示胸腔积液/肺水肿阈值标准差<0.05，稳定性良好
DEFAULT_THRESHOLDS: Dict[str, float] = {
    "cardiomegaly": 0.58,
    "effusion": 0.92,
    "pneumonia": 0.63,
    "infiltration": 0.50,
    "pneumothorax": 0.92,
    "nodule": 0.71,
    "edema": 0.90,
    "atelectasis": 0.74,
    "no_finding": 0.50,
}
