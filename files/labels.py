"""
统一标签定义模块

所有模块（训练、推理、评估、可视化、后端API）都应从此文件导入标签定义，
确保全项目标签名称、顺序、中文映射的一致性。

标签列表（9类）：
- 8种疾病异常 + 1种正常
- 顺序必须与 dataset.py LABEL_COLS 完全一致
"""

# 英文标签名（必须与 dataset.py 中的 LABEL_COLS 顺序一致）
LABEL_COLS = [
    "cardiomegaly",     # 心影增大
    "effusion",         # 胸腔积液
    "pneumonia",        # 肺炎
    "infiltration",     # 肺浸润
    "pneumothorax",     # 气胸
    "nodule",           # 肺结节
    "edema",            # 肺水肿
    "atelectasis",      # 肺不张
    "no_finding",       # 正常
]

# 中文标签名映射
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

# 反向映射
LABEL_NAMES_EN = {v: k for k, v in LABEL_NAMES_CN.items()}

# 疾病类别（不含"正常"）
DISEASE_LABELS = [l for l in LABEL_COLS if l != "no_finding"]
NUM_LABELS = len(LABEL_COLS)
NUM_DISEASES = len(DISEASE_LABELS)
