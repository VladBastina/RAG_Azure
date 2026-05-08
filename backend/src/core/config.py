"""
Application configuration using Pydantic Settings.
Load from environment variables or .env file.
"""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings"""

    # Azure OpenAI
    AZURE_OPENAI_ENDPOINT: str = ""
    AZURE_OPENAI_API_KEY: str = ""
    AZURE_OPENAI_API_VERSION: str = "2024-02-15-preview"
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT: str = "text-embedding-ada-002"
    AZURE_OPENAI_CHAT_DEPLOYMENT: str = "gpt-4"
    AZURE_OPENAI_EMBEDDING_MODEL: str = "text-embedding-ada-002"
    AZURE_OPENAI_VISION_DEPLOYMENT: str = "gpt-4o"  # Vision-capable model

    # LLM Provider Selection
    # Options: "azure" (Azure OpenAI) or "ollama" (local Ollama models)
    LLM_PROVIDER: str = "azure"

    # Ollama Settings (for local development)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "gemma4:e4b"  # Model to use for chat completions

    # Azure Storage
    AZURE_STORAGE_CONNECTION_STRING: str = ""
    AZURE_STORAGE_CONTAINER_NAME: str = "documents"
    AZURE_STORAGE_EMBEDDINGS_CONTAINER: str = "embeddings"

    # Embedding Provider Selection
    # Options: "azure" (Azure OpenAI), "local" (HuggingFace models), or "multimodal" (Nomic Embed 7B)
    EMBEDDING_PROVIDER: str = "azure"

    # Local Embedding Settings (for development)
    # Public models (no auth required):
    #   - sentence-transformers/all-MiniLM-L6-v2 (384 dim, very fast)
    #   - sentence-transformers/all-mpnet-base-v2 (768 dim, good quality)
    LOCAL_EMBEDDING_MODEL: str = "sentence-transformers/all-mpnet-base-v2"
    LOCAL_EMBEDDING_DEVICE: str = "cpu"  # "cpu", "cuda", or "mps" (for Apple Silicon)
    LOCAL_EMBEDDING_DIMENSIONS: int = 768  # all-mpnet-base-v2
    LOCAL_EMBEDDING_BATCH_SIZE: int = 32

    # Multimodal Embedding Settings (Nomic Embed Multimodal 3B)
    # Requires GPU (CUDA or MPS) - 3B parameter model
    MULTIMODAL_EMBEDDING_MODEL: str = "nomic-ai/nomic-embed-multimodal-3b"
    MULTIMODAL_EMBEDDING_DIMENSIONS: int = 2048  # 3B model output dimension
    MULTIMODAL_DEVICE: str = "cuda"  # "cuda", "mps", or "cpu" (very slow)

    # RAG Settings
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    MAX_RETRIEVED_CHUNKS: int = 5
    EMBEDDING_DIMENSIONS: int = 1536  # Default (will be overridden based on provider)

    # FAISS Settings
    FAISS_INDEX_TYPE: str = "IndexFlatL2"  # or "IndexIVFFlat" for larger datasets
    USE_IN_MEMORY_INDEX: bool = True  # False to load from blob each time

    # BM25 Settings
    BM25_ENABLED: bool = True
    BM25_K1: float = 1.2
    BM25_B: float = 0.75

    # Reranker Settings
    RERANKER_ENABLED: bool = True
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RERANKER_TOP_K: int = 10  # Retrieve more, then rerank

    # Hybrid Search Settings
    VECTOR_WEIGHT: float = 0.7  # Weight for vector search in hybrid
    BM25_WEIGHT: float = 0.3  # Weight for BM25 search in hybrid

    # Multimodal Settings
    MULTIMODAL_ENABLED: bool = True
    EXTRACT_IMAGES: bool = True
    DESCRIBE_IMAGES: bool = True
    VISION_MAX_IMAGE_SIZE: int = 20 * 1024 * 1024  # 20MB
    EXTRACT_TABLES: bool = True
    CHUNK_BY_STRUCTURE: bool = True  # Chunk by sections/structure instead of fixed size

    # API Settings
    API_PREFIX: str = "/api/v1"
    CORS_ORIGINS: list[str] = ["http://localhost:3000", "http://localhost:5173"]

    def get_embedding_dimensions(self) -> int:
        """Get embedding dimensions based on provider"""
        if self.EMBEDDING_PROVIDER == "local":
            return self.LOCAL_EMBEDDING_DIMENSIONS
        elif self.EMBEDDING_PROVIDER == "multimodal":
            return self.MULTIMODAL_EMBEDDING_DIMENSIONS
        return self.EMBEDDING_DIMENSIONS

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
