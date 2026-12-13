import os
import sys
import logging
from pathlib import Path

# 将 files/ 加入 Python 路径，以便复用模型和预处理逻辑
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "files"))

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import diagnosis, thresholds, health, chat, llm_config, model_performance
from app.llm.client_factory import llm_client

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    logger.info("启动 CXR 诊断 API 服务")
    # 预加载模型，避免首次诊断请求超时
    logger.info("开始预加载双模态融合模型...")
    try:
        from app.core.model_loader import get_model
        get_model()
        logger.info("模型预加载完成，可接受诊断请求")
    except Exception as e:
        logger.error("模型预加载失败: %s", e)
        logger.warning("模型将在首次诊断请求时加载（可能导致首次请求超时）")
    yield
    await llm_client.close()
    logger.info("服务已关闭")


app = FastAPI(
    title="胸部X光多模态辅助诊断系统",
    description="基于 BiomedCLIP + Qwen2.5 + LoRA 的双模态融合诊断模型，支持早期/晚期融合策略切换",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 配置
allowed_origins = os.getenv("CORS_ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(health.router)
app.include_router(diagnosis.router)
app.include_router(thresholds.router)
app.include_router(chat.router)
app.include_router(llm_config.router)
app.include_router(model_performance.router)


@app.get("/")
async def root():
    return {
        "message": "胸部X光多模态辅助诊断系统 API 服务",
        "docs": "/docs",
        "health": "/api/health",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
