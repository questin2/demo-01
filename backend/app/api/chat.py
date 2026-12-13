import logging
from fastapi import APIRouter, Body
from pydantic import BaseModel
from typing import Optional, List

from ..llm.client_factory import llm_client

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: Optional[List[ChatMessage]] = None


class ChatResponse(BaseModel):
    reply: str
    history: List[ChatMessage]


@router.post("/", response_model=ChatResponse)
async def chat(request: ChatRequest = Body(...)):
    """
    AI辅助诊断对话接口。

    用户可以与AI助手进行对话，询问关于胸部X光诊断的相关问题。
    AI助手会基于专业医学知识进行回答。
    """
    history_list = []
    if request.history:
        for msg in request.history:
            history_list.append({"role": msg.role, "content": msg.content})

    reply = await llm_client.chat(request.message, history_list)

    new_history = history_list.copy()
    new_history.append({"role": "user", "content": request.message})
    new_history.append({"role": "assistant", "content": reply})

    return ChatResponse(
        reply=reply,
        history=[ChatMessage(role=msg["role"], content=msg["content"]) for msg in new_history]
    )
