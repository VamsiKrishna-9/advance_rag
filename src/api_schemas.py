
from typing import List, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=8000)
    session_id: str = Field(..., min_length=1, max_length=128)
    role: Optional[str] = "guest"
    allowed_categories: Optional[List[str]] = None


class EmbedRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=200)


class ChatResponse(BaseModel):
    answer: str
    session_id: str


class HealthResponse(BaseModel):
    status: str
    service: str
    rag_loaded: bool
