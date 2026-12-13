from typing import Optional
from .base import LLMClient, MockLLMClient
from .client import RealLLMClient
from .config import LLMConfig


class DynamicLLMClient(LLMClient):
    """动态 LLM 客户端 - 根据当前配置实时切换实现"""
    
    def __init__(self):
        self._real_client: Optional[RealLLMClient] = None
        self._mock_client = MockLLMClient()
        self._last_provider: Optional[str] = None
    
    def _get_client(self) -> LLMClient:
        """根据当前配置获取合适的客户端"""
        provider = LLMConfig.get_provider()
        
        # 如果配置发生变化，重新创建 RealLLMClient
        if provider != self._last_provider:
            self._real_client = None
            self._last_provider = provider
        
        if not LLMConfig.is_enabled():
            return self._mock_client
        
        if not LLMConfig.is_ready():
            return self._mock_client
        
        # 创建或复用 RealLLMClient
        if self._real_client is None:
            self._real_client = RealLLMClient()
        
        return self._real_client
    
    async def explain(self, label: str, probability: float, image_context: str = "", risk_level: str = "") -> str:
        client = self._get_client()
        try:
            return await client.explain(label, probability, image_context, risk_level)
        except Exception as e:
            return f"[AI 调用失败: {str(e)}] 使用模拟模式响应。\n" + await self._mock_client.explain(label, probability, image_context, risk_level)
    
    async def summarize(self, results: list, image_quality: Optional[dict] = None) -> str:
        client = self._get_client()
        try:
            return await client.summarize(results, image_quality=image_quality)
        except Exception as e:
            return f"[AI 调用失败: {str(e)}] 使用模拟模式响应。\n" + await self._mock_client.summarize(results, image_quality=image_quality)
    
    async def chat(self, message: str, history: list = None) -> str:
        client = self._get_client()
        try:
            return await client.chat(message, history)
        except Exception as e:
            return f"[AI 调用失败: {str(e)}] 使用模拟模式响应。\n" + await self._mock_client.chat(message, history)
    
    async def close(self):
        if self._real_client:
            await self._real_client.close()


# 全局单例 - 动态客户端，会根据配置自动切换
llm_client = DynamicLLMClient()