"""
Main FastAPI Application
AzureRAG - Cheapest Viable RAG on Azure
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from core.config import settings
from api import documents, chat
from services.rag import rag_service
from services.vector_store import vector_store
from services.storage import storage_service
from services.llm_service import llm_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    # Startup: Initialize services
    print("Starting AzureRAG...")

    # Initialize vector store
    await rag_service.initialize_store(vector_store)

    # Try to load existing embeddings from blob storage
    try:
        all_embeddings = await storage_service.list_all_embeddings()
        if all_embeddings:
            from services.vector_store import DocumentChunk

            for emb_data in all_embeddings:
                chunks = []
                embeddings = []

                for chunk_data in emb_data.get("chunks", []):
                    chunk = DocumentChunk(
                        text=chunk_data["text"],
                        doc_id=emb_data["doc_id"],
                        chunk_index=chunk_data["index"],
                        metadata=chunk_data.get("metadata", {}),
                    )
                    chunks.append(chunk)
                    embeddings.append(chunk_data["embedding"])

                vector_store.add_chunks(chunks, embeddings)

            print(f"Loaded {len(all_embeddings)} documents with {vector_store.size} chunks")

            # Load BM25 index if enabled
            if settings.BM25_ENABLED:
                from services.bm25_service import bm25_service

                bm25_data = await storage_service.load_bm25_index()
                if bm25_data:
                    bm25_service.load_state(bm25_data)
                    print("Loaded BM25 index")
                else:
                    # Build BM25 index from loaded chunks
                    if vector_store.chunks:
                        bm25_service.index_chunks(vector_store.chunks)
                        await storage_service.save_bm25_index(bm25_service)
                        print("Built BM25 index from loaded documents")

        else:
            print("No existing embeddings found. Upload documents to get started.")
    except Exception as e:
        print(f"Could not load existing embeddings: {e}")

    yield

    # Shutdown: Cleanup
    print("Shutting down AzureRAG...")
    await llm_service.close()


# Create FastAPI app
app = FastAPI(
    title="AzureRAG API",
    description="Cheapest viable RAG on Azure using FAISS + Azure OpenAI",
    version="0.1.0",
    lifespan=lifespan,
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(documents.router, prefix=settings.API_PREFIX)
app.include_router(chat.router, prefix=settings.API_PREFIX)


@app.get("/")
async def root():
    """Root endpoint"""
    root_data = {
        "message": "AzureRAG API - Cheapest viable RAG on Azure",
        "docs": "/docs",
        "vector_store_size": vector_store.size,
    }

    # Add BM25 info if enabled
    if settings.BM25_ENABLED:
        from services.bm25_service import bm25_service
        root_data["bm25_index_size"] = bm25_service.size

    return root_data


@app.get("/health")
async def health():
    """Health check endpoint"""
    health_data = {
        "status": "healthy",
        "vector_store_size": vector_store.size,
        "cache_size": len(rag_service._cache),
    }

    # Add BM25 info if enabled
    if settings.BM25_ENABLED:
        from services.bm25_service import bm25_service
        health_data["bm25_index_size"] = bm25_service.size

    return health_data


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.main:app", host="0.0.0.0", port=8000, reload=True)
