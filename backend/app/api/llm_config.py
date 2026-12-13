from typing import Dict, Optional, List
from fastapi import APIRouter
from pydantic import BaseModel
from ..llm.config import LLMConfig

router = APIRouter(prefix="/api/llm", tags=["llm"])


class LLMConfigResponse(BaseModel):
    provider: str
    is_enabled: bool
    is_ready: bool
    base_url: str = ""
    model: str = ""
    has_api_key: bool = False
    providers: Dict[str, Dict]


class LLMConfigRequest(BaseModel):
    provider: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    model: Optional[str] = None


@router.get("/config", response_model=LLMConfigResponse)
async def get_llm_config():
    """获取当前LLM配置"""
    presets = LLMConfig.get_presets()
    # 脱敏处理：不返回实际的 API Key
    providers = {}
    for key, preset in presets.items():
        providers[key] = {
            "name": preset["name"],
            "base_url": preset["base_url"],
            "model": preset["model"],
            "description": preset["description"],
            "needs_key": preset.get("needs_key", False),
            "api_key": "",  # 不返回密钥
        }

    return LLMConfigResponse(
        provider=LLMConfig.get_provider(),
        is_enabled=LLMConfig.is_enabled(),
        is_ready=LLMConfig.is_ready(),
        base_url=LLMConfig.get_base_url(),
        model=LLMConfig.get_model(),
        has_api_key=bool(LLMConfig.get_api_key()),
        providers=providers,
    )


@router.post("/config", response_model=LLMConfigResponse)
async def update_llm_config(request: LLMConfigRequest):
    """更新LLM配置 - 立即生效"""
    LLMConfig.set_config(
        provider=request.provider,
        api_key=request.api_key or "",
        base_url=request.base_url or "",
        model=request.model or "",
    )

    presets = LLMConfig.get_presets()
    providers = {}
    for key, preset in presets.items():
        providers[key] = {
            "name": preset["name"],
            "base_url": preset["base_url"],
            "model": preset["model"],
            "description": preset["description"],
            "needs_key": preset.get("needs_key", False),
            "api_key": "",
        }

    return LLMConfigResponse(
        provider=LLMConfig.get_provider(),
        is_enabled=LLMConfig.is_enabled(),
        is_ready=LLMConfig.is_ready(),
        base_url=LLMConfig.get_base_url(),
        model=LLMConfig.get_model(),
        has_api_key=bool(LLMConfig.get_api_key()),
        providers=providers,
    )


@router.get("/test")
async def test_llm_connection():
    """测试当前LLM连接是否可用"""
    if not LLMConfig.is_enabled():
        return {"status": "mock", "message": "当前为模拟模式，无需测试连接"}

    if not LLMConfig.is_ready():
        return {"status": "error", "message": "配置不完整，请填写所有必要参数"}

    try:
        from ..llm.client import RealLLMClient
        client = RealLLMClient()
        result = await client.chat("你好，请回复'连接成功'四个字")
        await client.close()

        if result and "连接成功" in result:
            return {"status": "ok", "message": "连接成功", "response": result}
        else:
            return {"status": "ok", "message": "连接成功，但响应异常", "response": result}
    except Exception as e:
        return {"status": "error", "message": f"连接失败: {str(e)}"}


class DetectModelsRequest(BaseModel):
    provider: str
    base_url: str
    api_key: Optional[str] = None


class DetectModelsResponse(BaseModel):
    provider: str
    available: bool
    models: List[Dict] = []
    message: str = ""


@router.post("/detect-models", response_model=DetectModelsResponse)
async def detect_models(request: DetectModelsRequest):
    """检测指定提供商可用的模型列表（POST方式，避免API Key泄露到URL）"""
    from openai import AsyncOpenAI

    try:
        client = AsyncOpenAI(
            base_url=request.base_url,
            api_key=request.api_key or "dummy-key",
            timeout=10.0
        )
        
        models = await client.models.list()
        model_list = []
        for model in models.data:
            model_info = {"name": model.id}
            if hasattr(model, 'created'):
                model_info["modified_at"] = model.created
            model_list.append(model_info)
        
        await client.close()
        
        return DetectModelsResponse(
            provider=request.provider,
            available=True,
            models=model_list,
            message=f"成功检测到 {len(model_list)} 个可用模型"
        )
    except Exception as e:
        return DetectModelsResponse(
            provider=request.provider,
            available=False,
            models=[],
            message=f"检测失败: {str(e)}"
        )
