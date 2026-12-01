
import os
import hmac
from typing import Dict, List

from dotenv import load_dotenv

from fastapi import (
    FastAPI,
    HTTPException,
    Depends
)

from fastapi.middleware.cors import CORSMiddleware

from fastapi.security import (
    HTTPBearer,
    HTTPAuthorizationCredentials
)

from langchain_core.messages import HumanMessage, AIMessage

from src.rag_pipeline import rag_chain
from src.config import embeddings

from src.api_schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    EmbedRequest
)


# =========================================================
# 1. ENVIRONMENT CONFIGURATION
# =========================================================

load_dotenv(override=True)


# =========================================================
# 2. FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="Advanced RAG API",
    description="Role-Based Conversational RAG API for MediAI",
    version="2.0.0"
)


# =========================================================
# 3. CORS CONFIGURATION
# =========================================================

origins = os.getenv("CORS_ORIGINS", "*").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in origins],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# 4. API AUTHENTICATION
# =========================================================

security = HTTPBearer(auto_error=False)


def verify_api_key(
    credentials: HTTPAuthorizationCredentials = Depends(security)
):

    expected_key = os.getenv("RAG_API_KEY")

    if not expected_key:
        raise HTTPException(
            status_code=500,
            detail="API key not configured"
        )

    if (
        credentials is None
        or not hmac.compare_digest(
            credentials.credentials,
            expected_key
        )
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key"
        )


# =========================================================
# 5. CONVERSATION HISTORY
# =========================================================

store: Dict[str, List] = {}


# =========================================================
# 6. ROOT ROUTE
# =========================================================

@app.get("/")
def home():

    return {
        "service": "Advanced RAG API",
        "status": "running",
        "version": "2.0.0",
        "docs": "/docs"
    }


# =========================================================
# 7. HEALTH CHECK
# =========================================================

@app.get("/health", response_model=HealthResponse)
def health():

    return {
        "status": "healthy",
        "service": "advanced-rag-api",
        "rag_loaded": rag_chain is not None
    }


# =========================================================
# 8. DOCUMENT EMBEDDING API
# =========================================================

@app.post(
    "/api/rag/embed",
    dependencies=[Depends(verify_api_key)]
)
def embed_texts(payload: EmbedRequest):

    try:

        texts = [
            text.strip()
            for text in payload.texts
        ]

        if not texts or any(not text for text in texts):
            raise HTTPException(
                status_code=400,
                detail="Texts cannot be empty"
            )

        vectors = embeddings.embed_documents(texts)

        if len(vectors) != len(texts):
            raise ValueError(
                "Embedding count does not match text count"
            )

        model_name = getattr(
            embeddings,
            "model_name",
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        return {
            "embeddings": vectors,
            "model": model_name
        }

    except HTTPException:
        raise

    except Exception as e:

        print("Embedding Error:", str(e))

        raise HTTPException(
            status_code=500,
            detail="Failed to generate document embeddings"
        )


# =========================================================
# 9. ROLE-BASED CHAT API
# =========================================================

@app.post(
    "/api/rag/chat",
    response_model=ChatResponse,
    dependencies=[Depends(verify_api_key)]
)
def chat(request: ChatRequest):

    try:

        session_id = request.session_id
        question = request.question.strip()

        if not question:
            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty"
            )

        if session_id not in store:
            store[session_id] = []

        chat_history = store[session_id]

        result = rag_chain.invoke({

            "input": question,

            "chat_history": chat_history[-10:],

            "role": request.role or "guest",

            "allowed_categories": (
                request.allowed_categories
                if request.allowed_categories is not None
                else ["common"]
            )

        })

        if isinstance(result, dict):

            answer = (
                result.get("answer")
                or result.get("output")
                or result.get("response")
                or str(result)
            )

        else:
            answer = str(result)

        chat_history.append(
            HumanMessage(content=question)
        )

        chat_history.append(
            AIMessage(content=answer)
        )

        return ChatResponse(
            answer=answer,
            session_id=session_id
        )

    except HTTPException:
        raise

    except Exception as e:

        print("RAG Error:", str(e))

        raise HTTPException(
            status_code=500,
            detail="Error processing your question"
        )


# =========================================================
# 10. CLEAR SESSION HISTORY
# =========================================================

@app.delete(
    "/api/rag/session/{session_id}",
    dependencies=[Depends(verify_api_key)]
)
def clear_session(session_id: str):

    store.pop(session_id, None)

    return {
        "message": "Chat history cleared successfully",
        "session_id": session_id
    }
