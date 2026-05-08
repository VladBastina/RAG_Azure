"""
Chat API Routes
Handle RAG-powered chat queries
"""
from fastapi import APIRouter, HTTPException

from models.schemas import ChatRequest, ChatResponse
from services.rag import rag_service

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/ask", response_model=ChatResponse)
async def ask_question(request: ChatRequest):
    """
    Ask a question using RAG (Retrieval-Augmented Generation)

    The system will:
    1. Retrieve relevant document chunks
    2. Generate an answer using Azure OpenAI
    3. Return the response with source citations
    """
    if not rag_service.vector_store or rag_service.vector_store.size == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed. Please upload documents first.",
        )

    # Convert conversation history
    history = None
    if request.conversation_history:
        history = [msg.dict() for msg in request.conversation_history]

    # Get response from RAG service
    result = await rag_service.ask(
        query=request.query,
        conversation_history=history,
        use_cache=request.use_cache,
    )

    return result


@router.post("/clear-cache")
async def clear_cache():
    """Clear the response cache"""
    rag_service.clear_cache()
    return {"status": "cache_cleared"}


@router.get("/health")
async def chat_health():
    """Check the chat service health"""
    return {
        "status": "healthy",
        "vector_store_size": rag_service.vector_store.size if rag_service.vector_store else 0,
        "cache_size": len(rag_service._cache),
    }
