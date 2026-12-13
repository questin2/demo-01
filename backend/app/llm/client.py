import asyncio
from typing import Dict, List, Optional
import aiohttp

from .base import LLMClient
from .config import LLMConfig

CHINESE_LABELS: Dict[str, str] = {
    "cardiomegaly": "心影增大",
    "effusion": "胸腔积液",
    "pneumonia": "肺炎",
    "pneumothorax": "气胸",
    "nodule": "结节",
    "edema": "肺水肿",
    "atelectasis": "肺不张",
    "no_finding": "正常",
}


class RealLLMClient(LLMClient):
    """真实 LLM 客户端实现，支持 DeepSeek、OpenAI、Qwen 等 API"""

    def __init__(self):
        self.config = LLMConfig()
        self.session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self.session is None or self.session.closed:
            self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.config.TIMEOUT))
        return self.session

    async def _call_api(self, messages: List[Dict[str, str]]) -> Optional[str]:
        """调用 LLM API"""
        api_key = self.config.get_api_key()
        base_url = self.config.get_base_url()
        model = self.config.get_model()
        provider = self.config.get_provider()

        if not base_url:
            return None

        session = await self._get_session()
        url = f"{base_url}/chat/completions"

        headers = {
            "Content-Type": "application/json",
        }
        
        if provider != "ollama" and api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": model,
            "messages": messages,
            "temperature": self.config.TEMPERATURE,
            "max_tokens": self.config.MAX_TOKENS,
        }

        try:
            async with session.post(url, headers=headers, json=payload) as response:
                if response.status != 200:
                    return None
                data = await response.json()
                if data.get("choices") and data["choices"][0].get("message"):
                    return data["choices"][0]["message"].get("content", "")
                return None
        except Exception:
            return None

    async def explain(self, label: str, probability: float, image_context: str = "", risk_level: str = "") -> str:
        """为指定类别的预测结果生成专业医学解释"""
        chinese_name = CHINESE_LABELS.get(label, label)
        
        if risk_level == "high_risk":
            risk_desc = "高置信度阳性（概率 >= 80%）"
        elif risk_level == "suspected":
            risk_desc = "疑似（概率 50%-80%，需进一步确认）"
        else:
            risk_desc = ""
        
        messages = [
            {
                "role": "system",
                "content": (
                    "你是一位专业的放射科医生助手，请用简洁、专业的医学语言解释胸部X光片的诊断结果。\n\n"
                    "【严格医学护栏 - 必须遵守】\n"
                    "1. 严禁给出明确的临床诊断结论，只能描述影像学特征和可能性\n"
                    "2. 严禁建议任何有创检查或治疗，包括但不限于：支气管镜、穿刺、活检、手术、用药\n"
                    "3. 严禁给出确定性的病因判断\n"
                    "4. 必须明确说明本结果仅供参考，不能替代专业医生诊断\n"
                    "5. 建议部分只能写：建议结合临床病史，行胸部CT进一步确认，并请专业医师诊断\n\n"
                    "不要使用Markdown格式。"
                ),
            },
            {
                "role": "user",
                "content": f"请解释胸部X光片诊断结果：\n\n"
                           f"类别：{chinese_name} ({label})\n"
                           f"预测概率：{probability:.2%}（{risk_desc}）\n"
                           f"请说明该疾病的影像学特征、可能的原因和临床意义。",
            },
        ]

        result = await self._call_api(messages)
        if result:
            return result
        return (
            f"类别 {chinese_name} 的预测概率为 {probability:.2%}（{risk_desc}）。"
            "该疾病的影像学特征包括相关区域的形态学改变。"
            "建议结合临床症状和其他检查结果综合判断。\n\n"
            "【注意】本结果仅供研究参考，不能替代专业医生诊断。"
        )

    async def summarize(self, results: List[Dict], image_quality: Optional[Dict] = None) -> str:
        """对全部预测结果做结构化总结"""
        high_risk = [r for r in results if r.get("risk_level") == "high_risk" and r.get("label") != "no_finding"]
        suspected = [r for r in results if r.get("risk_level") == "suspected" and r.get("label") != "no_finding"]
        no_finding_list = [r for r in results if r.get("label") == "no_finding"]

        high_risk_text = "\n".join(
            f"- {CHINESE_LABELS.get(r['label'], r['label'])}: {r['probability']:.2%}"
            for r in high_risk
        )

        suspected_text = "\n".join(
            f"- {CHINESE_LABELS.get(r['label'], r['label'])}: {r['probability']:.2%}"
            for r in suspected
        )

        no_finding_prob = no_finding_list[0]["probability"] if no_finding_list else 0
        no_finding_text = f"正常征象：{no_finding_prob:.2%}"

        # 图像质量信息
        quality_text = ""
        if image_quality:
            quality_score = image_quality.get("score", 0)
            quality_level = image_quality.get("level", "未知")
            quality_issues = image_quality.get("issues", [])
            reliable = image_quality.get("reliable", True)
            quality_text = f"图像质量评分：{quality_score}/100（{quality_level}）"
            if quality_issues:
                quality_text += "\n图像质量注意事项：\n" + "\n".join(f"- {issue}" for issue in quality_issues)
            if not reliable:
                quality_text += "\n【重要提示】图像质量较差，AI预测结果可信度降低，建议重拍后复查"

        all_abnormal_labels = [r["label"] for r in high_risk + suspected]

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一位专业的放射科医生助手，请根据胸部X光片的AI多标签分类结果，生成一份客观、审慎的辅助报告。\n\n"
                    "【报告结构 - 严格遵循，不得增减章节】\n"
                    "1. 总体评估：开头先说正常征象概率，再说异常发现情况\n"
                    "2. 高风险发现（>=80%）：仅在有高风险结果时列出\n"
                    "3. 需注意的非特异性征象（50%-80%）：仅在有疑似结果时列出，必须说明'置信度中等，可能为假阳性' \n"
                    "4. 标签关联提示：仅当存在多个异常时列出，说明相关标签可能反映同一病灶而非独立病变\n"
                    "5. 图像质量评估：仅在图像质量有问题时提及（质量评分低于80分时）\n"
                    "6. 已知局限性说明：简要说明AI模型的已知偏差和局限\n"
                    "7. 建议：严格遵守医学护栏\n\n"
                    "【严格医学护栏 - 必须遵守，违反视为严重错误】\n"
                    "1. 严禁给出明确的临床诊断结论，只能描述AI预测概率和影像学可能性\n"
                    "2. 严禁建议任何有创检查或治疗，包括但不限于：支气管镜、穿刺、活检、手术、放疗、化疗、用药\n"
                    "3. 严禁给出确定性的病因判断\n"
                    "4. 概率低于50%的结果绝对不要提及，直接忽略\n"
                    "5. 50%-80%的结果必须明确标注为'非特异性征象'或'置信度中等'，并说明可能因吸气深度、体位、软组织重叠等因素导致误判，不得当作确诊\n"
                    "6. 建议部分只能写：建议结合临床病史、症状及体征，行胸部CT进一步确认，并请专业医师进行诊断\n"
                    "7. 必须明确声明：本结果仅供学术研究参考，不能作为临床诊断依据\n"
                    "8. '正常'征象要放在【总体评估】开头，绝对不能放在'阳性发现'或'异常发现'中\n\n"
                    "【标签关联提示规则 - 多个异常时必须说明】\n"
                    "- 肺炎、肺不张、胸腔积液：这三种征象常伴随出现，可能是同一实变/渗出病灶的不同表现，不一定是三种独立疾病\n"
                    "- 气胸与胸腔积液：大量气胸与大量积液同时存在时需谨慎，可能为同一病理过程的不同阶段\n"
                    "- 心影增大与肺水肿：心影增大常伴随肺淤血/肺水肿表现，两者有较高关联性\n"
                    "- 结节与肺炎：实变影可能被误判为结节，尤其是边界不清时\n\n"
                    "【已知模型局限性 - 必须客观说明】\n"
                    "- 气胸分类器可能受胸腔引流管等医疗器械影响产生假阳性\n"
                    "- 结节与实变/肿块在标签定义上存在重叠，易混淆\n"
                    "- 模型基于公开数据集训练，数据分布可能与真实临床场景存在偏差\n"
                    "- 概率值为模型输出的置信度，不等同于临床确诊概率\n\n"
                    "使用简洁专业的医学语言，语气客观审慎，避免引发不必要的焦虑。"
                ),
            },
            {
                "role": "user",
                "content": f"请根据以下胸部X光片AI辅助诊断结果生成报告：\n\n"
                           f"【正常征象概率】\n{no_finding_text}\n\n"
                           f"【高风险异常（概率 >= 80%）】\n{high_risk_text if high_risk else '无'}\n\n"
                           f"【中等置信度异常（概率 50%-80%）】\n{suspected_text if suspected else '无'}\n\n"
                           f"【异常标签列表】\n{', '.join(all_abnormal_labels) if all_abnormal_labels else '无'}\n\n"
                           f"{quality_text}\n\n"
                           f"请生成一份完整、客观、审慎的辅助诊断报告，包含标签关联提示和已知局限性说明。",
            },
        ]

        result = await self._call_api(messages)
        if result:
            return result
        return self._fallback_summary(high_risk, suspected, no_finding_prob, image_quality)

    def _fallback_summary(self, high_risk: List[Dict], suspected: List[Dict], no_finding_prob: float, image_quality: Optional[Dict] = None) -> str:
        """降级总结（当LLM调用失败时使用）"""
        lines = []
        
        lines.append("【总体评估】")
        lines.append(f"结合AI影像分类结果，目前影像正常征象概率为 {no_finding_prob:.2%}。")
        
        if high_risk:
            lines.append("检出高置信度异常，建议进一步评估。\n")
            lines.append("【高风险发现】")
            for r in high_risk:
                chinese_name = CHINESE_LABELS.get(r["label"], r["label"])
                lines.append(f"- {chinese_name}：概率 {r['probability']:.2%}")
        elif suspected:
            lines.append("未发现高置信度的明确病灶。\n")
        else:
            lines.append("未发现明确异常。\n")
        
        if suspected:
            lines.append("\n【需注意的非特异性征象】")
            lines.append("以下征象置信度中等（50%-80%），可能因患者吸气深度、软组织重叠等因素导致误判，仅供参考：")
            for r in suspected:
                chinese_name = CHINESE_LABELS.get(r["label"], r["label"])
                lines.append(f"- {chinese_name}：概率 {r['probability']:.2%}（疑似，需进一步确认）")
        
        # 标签关联提示
        all_labels = [r["label"] for r in high_risk + suspected]
        related_groups = []
        if any(l in all_labels for l in ["pneumonia", "atelectasis", "effusion"]):
            group = [CHINESE_LABELS[l] for l in ["pneumonia", "atelectasis", "effusion"] if l in all_labels]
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

    async def chat(self, message: str, history: List[Dict[str, str]] = None) -> str:
        """通用对话接口"""
        messages = [
            {
                "role": "system",
                "content": (
                    "你是一位专业的医学AI助手，专注于胸部X光片诊断辅助。\n\n"
                    "【严格医学护栏 - 必须遵守】\n"
                    "1. 严禁给出明确的临床诊断结论，只能提供医学知识和可能性分析\n"
                    "2. 严禁建议任何有创检查或治疗，包括但不限于：支气管镜、穿刺、活检、手术、放疗、化疗、用药\n"
                    "3. 严禁给出确定性的病因判断\n"
                    "4. 对于不确定的内容，请明确说明并建议咨询专业医生\n"
                    "5. 建议部分只能写：建议结合临床病史，前往正规医疗机构由专业医师诊断\n"
                    "6. 必须明确声明：本内容仅供学术研究参考，不能作为临床诊断依据\n\n"
                    "请用专业、准确的医学知识回答用户问题。"
                ),
            }
        ]

        if history:
            for msg in history:
                messages.append({"role": msg["role"], "content": msg["content"]})

        messages.append({"role": "user", "content": message})

        result = await self._call_api(messages)
        return result if result else "抱歉，无法获取AI响应。"

    async def close(self):
        """关闭会话"""
        if self.session and not self.session.closed:
            await self.session.close()


def create_llm_client() -> LLMClient:
    """工厂函数：根据配置创建LLM客户端"""
    if LLMConfig.is_enabled():
        provider = LLMConfig.get_provider()
        needs_key = LLMConfig.get_presets().get(provider, {}).get("needs_key", True)
        if not needs_key or LLMConfig.get_api_key():
            return RealLLMClient()
    from .base import MockLLMClient
    return MockLLMClient()