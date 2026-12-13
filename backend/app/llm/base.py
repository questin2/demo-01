import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional


logger = logging.getLogger(__name__)


class LLMClient(ABC):
    """
    LLM 可解释性 / 诊断理由生成接口。
    支持 DeepSeek、OpenAI、Qwen 等大模型 API。
    """

    @abstractmethod
    async def explain(self, label: str, probability: float, image_context: str = "", risk_level: str = "") -> str:
        """为指定类别的预测结果生成解释文本"""
        pass

    @abstractmethod
    async def summarize(self, results: List[Dict], image_quality: Optional[Dict] = None) -> str:
        """对全部预测结果做结构化总结"""
        pass

    @abstractmethod
    async def chat(self, message: str, history: List[Dict[str, str]] | None = None) -> str:
        """通用对话接口"""
        pass

    def update_config(self, config: Dict):
        """更新配置"""
        pass


class MockLLMClient(LLMClient):
    """Mock 实现，用于占位和本地调试"""

    async def explain(self, label: str, probability: float, image_context: str = "", risk_level: str = "") -> str:
        label_names: Dict[str, str] = {
            "cardiomegaly": "心影增大",
            "effusion": "胸腔积液",
            "pneumonia": "肺炎",
            "pneumothorax": "气胸",
            "nodule": "结节",
            "edema": "肺水肿",
            "atelectasis": "肺不张",
            "no_finding": "正常",
        }
        chinese_name = label_names.get(label, label)
        
        if risk_level == "high_risk":
            risk_desc = "高置信度阳性"
        elif risk_level == "suspected":
            risk_desc = "疑似（置信度中等）"
        else:
            risk_desc = ""
        
        return (
            f"[模拟模式] {chinese_name}\n"
            f"预测概率：{probability:.2%}（{risk_desc}）\n\n"
            f"影像学特征：胸部X光片显示相关区域存在形态学异常改变。\n"
            f"临床意义：建议结合患者临床症状、体征及其他检查结果进行综合评估。\n\n"
            f"【注意】本结果仅供研究参考，不能替代专业医生诊断。"
        )

    async def summarize(self, results: List[Dict], image_quality: Optional[Dict] = None) -> str:
        label_names: Dict[str, str] = {
            "cardiomegaly": "心影增大",
            "effusion": "胸腔积液",
            "pneumonia": "肺炎",
            "pneumothorax": "气胸",
            "nodule": "结节",
            "edema": "肺水肿",
            "atelectasis": "肺不张",
            "no_finding": "正常",
        }
        
        high_risk = [r for r in results if r.get("risk_level") == "high_risk" and r.get("label") != "no_finding"]
        suspected = [r for r in results if r.get("risk_level") == "suspected" and r.get("label") != "no_finding"]
        no_finding_list = [r for r in results if r.get("label") == "no_finding"]
        no_finding_prob = no_finding_list[0]["probability"] if no_finding_list else 0
        
        lines = ["[模拟模式]"]
        lines.append("【总体评估】")
        lines.append(f"结合AI影像分类结果，目前影像正常征象概率为 {no_finding_prob:.2%}。")
        
        if high_risk:
            lines.append("检出高置信度异常，建议进一步评估。\n")
            lines.append("【高风险发现】")
            for r in high_risk:
                lines.append(f"- {label_names.get(r['label'], r['label'])}: {r['probability']:.2%}")
        elif suspected:
            lines.append("未发现高置信度的明确病灶。\n")
        else:
            lines.append("未发现明确异常。\n")
        
        if suspected:
            lines.append("\n【需注意的非特异性征象】")
            lines.append("以下征象置信度中等（50%-80%），可能因患者吸气深度、软组织重叠等因素导致误判，仅供参考：")
            for r in suspected:
                lines.append(f"- {label_names.get(r['label'], r['label'])}: {r['probability']:.2%}（疑似，需进一步确认）")
        
        # 标签关联提示
        all_labels = [r["label"] for r in high_risk + suspected]
        related_groups = []
        if any(l in all_labels for l in ["pneumonia", "atelectasis", "effusion"]):
            group = [label_names[l] for l in ["pneumonia", "atelectasis", "effusion"] if l in all_labels]
            if len(group) >= 2:
                related_groups.append(f"- {'、'.join(group)}：这些征象常伴随出现，可能反映同一实变/渗出病灶而非独立病变")
        if "pneumothorax" in all_labels and "effusion" in all_labels:
            related_groups.append("- 气胸与胸腔积液：两者同时存在需谨慎，可能为同一病理过程的不同阶段")
        
        if related_groups:
            lines.append("\n【标签关联提示】")
            lines.append("以下异常标签之间可能存在病理关联，建议结合影像综合判断：")
            lines.extend(related_groups)
        
        # 图像质量
        if image_quality:
            quality_score = image_quality.get("score", 0)
            quality_level = image_quality.get("level", "未知")
            quality_issues = image_quality.get("issues", [])
            if quality_score < 80 or quality_issues:
                lines.append("\n【图像质量评估】")
                lines.append(f"图像质量评分：{quality_score}/100（{quality_level}）")
                if quality_issues:
                    for issue in quality_issues:
                        lines.append(f"- {issue}")
                if not image_quality.get("reliable", True):
                    lines.append("【重要提示】图像质量较差，AI预测结果可信度降低")
        
        # 已知局限性
        if high_risk or suspected:
            lines.append("\n【已知模型局限性】")
            lines.append("- 气胸分类器可能受胸腔引流管等医疗器械影响产生假阳性")
            lines.append("- 结节与实变/肿块在标签定义上存在重叠，易混淆")
            lines.append("- 概率值为模型输出的置信度，不等同于临床确诊概率")
        
        lines.append("\n【建议】")
        lines.append("1. 本结果仅供学术研究使用，不能作为临床诊断依据")
        lines.append("2. 建议结合临床病史、症状及体征，行胸部CT进一步确认")
        lines.append("3. 请务必前往正规医疗机构，由专业医师进行诊断和治疗")
        
        return "\n".join(lines)

    async def chat(self, message: str, history: List[Dict[str, str]] | None = None) -> str:
        return (
            "您好！我是您的AI诊断助手。\n\n"
            "[模拟模式] 当前系统未配置真实大模型API。\n\n"
            "您可以问我：\n"
            "- 各种胸部疾病的影像学特征\n"
            "- 如何解读诊断结果\n"
            "- 相关医学知识\n\n"
            f"您的问题：{message}"
        )
