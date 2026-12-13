from .diagnosis import router as diagnosis_router
from .thresholds import router as thresholds_router
from .health import router as health_router
from .chat import router as chat_router
from .llm_config import router as llm_config_router

__all__ = ["diagnosis_router", "thresholds_router", "health_router", "chat_router", "llm_config_router"]