import os
import json
from pathlib import Path
from typing import Optional


class LLMConfig:
    """LLM 动态配置类 - 支持运行时修改和持久化"""
    
    _CONFIG_FILE = Path(__file__).resolve().parents[3] / "config" / "llm_config.json"
    
    # 当前活跃配置（运行时可修改）
    _provider: str = os.getenv("LLM_PROVIDER", "mock").lower()
    _api_key: str = ""
    _base_url: str = ""
    _model: str = ""
    
    # 预设提供商配置
    _presets: dict = {
        "deepseek": {
            "name": "DeepSeek",
            "base_url": "https://api.deepseek.com/v1",
            "model": "deepseek-chat",
            "description": "深度求索，高性能中文大模型",
            "needs_key": True,
        },
        "openai": {
            "name": "OpenAI",
            "base_url": "https://api.openai.com/v1",
            "model": "gpt-4o-mini",
            "description": "OpenAI 官方接口",
            "needs_key": True,
        },
        "qwen": {
            "name": "Qwen (阿里云)",
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "model": "qwen2.5-7b-chat",
            "description": "阿里云通义千问大模型",
            "needs_key": True,
        },
        "ollama": {
            "name": "Ollama (本地)",
            "base_url": "http://localhost:11434/v1",
            "model": "qwen2.5:7b",
            "description": "本地部署的开源大模型，无需API密钥",
            "needs_key": False,
        },
        "mock": {
            "name": "模拟模式",
            "base_url": "",
            "model": "",
            "description": "离线模拟模式，无需API密钥",
            "needs_key": False,
        },
    }
    
    TIMEOUT = int(os.getenv("LLM_TIMEOUT", "60"))
    MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2000"))
    TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
    
    @classmethod
    def get_presets(cls) -> dict:
        """获取所有预设提供商配置"""
        return cls._presets.copy()
    
    @classmethod
    def get_provider(cls) -> str:
        """获取当前提供商"""
        return cls._provider
    
    @classmethod
    def set_provider(cls, provider: str):
        """设置当前提供商，并应用预设配置"""
        provider = provider.lower()
        if provider in cls._presets:
            cls._provider = provider
            preset = cls._presets[provider]
            cls._base_url = preset["base_url"]
            cls._model = preset["model"]
            # Ollama 和 mock 不需要 API Key
            if preset.get("needs_key", False) and not cls._api_key:
                cls._api_key = ""
    
    @classmethod
    def set_config(cls, provider: str, api_key: str = "", base_url: str = "", model: str = ""):
        """设置完整配置"""
        cls._provider = provider.lower()
        if api_key:
            cls._api_key = api_key
        if base_url:
            cls._base_url = base_url
        if model:
            cls._model = model
        cls._save_config()
    
    @classmethod
    def get_api_key(cls) -> Optional[str]:
        """获取当前API密钥"""
        return cls._api_key if cls._api_key else None
    
    @classmethod
    def get_base_url(cls) -> str:
        """获取当前基础URL"""
        return cls._base_url
    
    @classmethod
    def get_model(cls) -> str:
        """获取当前模型名称"""
        return cls._model
    
    @classmethod
    def is_enabled(cls) -> bool:
        """检查是否启用了真实LLM"""
        return cls._provider != "mock"
    
    @classmethod
    def is_ready(cls) -> bool:
        """检查配置是否完整可用"""
        if cls._provider == "mock":
            return True
        if cls._provider == "ollama":
            return bool(cls._base_url and cls._model)
        # 其他云服务需要 API Key
        return bool(cls._api_key and cls._base_url and cls._model)
    
    @classmethod
    def _save_config(cls):
        """保存配置到文件"""
        try:
            cls._CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
            config_data = {
                "provider": cls._provider,
                "api_key": cls._api_key,
                "base_url": cls._base_url,
                "model": cls._model,
            }
            with open(cls._CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(config_data, f, indent=2, ensure_ascii=False)
        except Exception:
            pass
    
    @classmethod
    def _load_config(cls):
        """从文件加载配置"""
        if cls._CONFIG_FILE.exists():
            try:
                with open(cls._CONFIG_FILE, "r", encoding="utf-8") as f:
                    config_data = json.load(f)
                cls._provider = config_data.get("provider", cls._provider)
                cls._api_key = config_data.get("api_key", cls._api_key)
                cls._base_url = config_data.get("base_url", cls._base_url)
                cls._model = config_data.get("model", cls._model)
            except Exception:
                pass
    
    @classmethod
    def get_status(cls) -> dict:
        """获取当前配置状态"""
        return {
            "provider": cls._provider,
            "is_enabled": cls.is_enabled(),
            "is_ready": cls.is_ready(),
            "base_url": cls._base_url,
            "model": cls._model,
            "has_api_key": bool(cls._api_key),
        }


# 初始化时从文件加载保存的配置
LLMConfig._load_config()

# 如果文件没有配置，从环境变量加载默认配置
if not LLMConfig._base_url:
    LLMConfig.set_provider(LLMConfig._provider)
    
    # 如果环境变量中提供了 API Key，加载它
    _env_keys = {
        "deepseek": "DEEPSEEK_API_KEY",
        "openai": "OPENAI_API_KEY",
        "qwen": "QWEN_API_KEY",
    }
    _provider = LLMConfig.get_provider()
    if _provider in _env_keys:
        _key = os.getenv(_env_keys[_provider], "")
        if _key:
            LLMConfig.set_config(_provider, api_key=_key)
