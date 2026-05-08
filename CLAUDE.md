# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AzureRAG is a minimal-cost RAG (Retrieval-Augmented Generation) implementation on Azure with hybrid search and multimodal processing capabilities. The key design decisions are:
- **FAISS for in-memory vector search** instead of Azure AI Search (cost savings)
- **BM25 for keyword-based retrieval** (complements semantic search)
- **Cross-encoder reranking** (improves retrieval quality)
- **Multimodal document processing** for SOPs with images and tables

**Architecture:** Blob Storage (docs + embeddings) → Container App (FastAPI + FAISS + BM25) → Azure OpenAI → Static Web App (React)

## Development Commands

### Backend (FastAPI)
```bash
cd backend
pip install -r requirements.txt
uvicorn src.main:app --reload
```

### Frontend (React + TypeScript)
```bash
cd frontend
npm install
npm run dev      # Development server (Vite)
npm run build    # Production build
npm run lint     # ESLint
```

### Docker
```bash
cd backend
docker build -t azurerag-api:latest .
```

## Architecture

### Backend Structure (`backend/src/`)
- **`main.py`**: FastAPI app with lifespan manager that loads embeddings and BM25 index from blob storage on startup
- **`api/`**: Route handlers (`documents.py` for upload/delete, `chat.py` for RAG queries)
- **`services/`**: Core business logic
  - **`rag.py`**: `RAGService` - orchestrates indexing, retrieval, and generation. Supports hybrid search, reranking, and multimodal processing.
  - **`vector_store.py`**: `VectorStore` - FAISS-based vector search with `DocumentChunk` model. Supports IndexFlatL2 (exact) or IndexIVFFlat (approximate) index types. Includes `search_hybrid()` for combining vector and BM25 scores.
  - **`embeddings.py`**: Azure OpenAI, local HuggingFace, or multimodal embeddings
  - **`llm_service.py`**: `LLMService` - Unified LLM provider supporting Azure OpenAI and Ollama for local development
  - **`bm25_service.py`**: `BM25Service` - keyword-based retrieval using rank-bm25 library with configurable k1 and b parameters
  - **`reranker_service.py`**: `RerankerService` - cross-encoder reranking using sentence-transformers for improved result quality
  - **`vision_service.py`**: `VisionService` - Azure OpenAI GPT-4o vision for describing images and summarizing tables (vision requires Azure, table summaries use configured LLM)
  - **`storage.py`**: `BlobStorageService` - handles document, embedding, BM25 index, image description, and table summary persistence
  - **`document_processor.py`**: Parses PDF/DOCX/TXT with image and table extraction. Supports **semantic chunking** - one chunk per document section with images and tables associated by page number.
- **`core/config.py`**: `Settings` class using pydantic-settings for environment variable configuration

### RAG Pipeline Flow (with Multimodal Support)
1. Document upload via `POST /api/v1/documents/upload`
2. `document_processor` parses document:
   - Extracts text, images, and tables
   - For PDFs: uses PyMuPDF for image extraction
3. If multimodal enabled:
   - `vision_service` generates descriptions for extracted images
   - `vision_service` summarizes extracted tables
4. Chunks are enriched with image descriptions and table summaries
5. `embedding_service` generates embeddings for each chunk
6. `vector_store` adds chunks to FAISS index
7. `bm25_service` updates BM25 index (if enabled)
8. `storage_service` persists embeddings, image descriptions, table summaries, and BM25 index
9. Chat query via `POST /api/v1/chat/ask`:
   - Performs hybrid retrieval (vector + BM25)
   - Reranks results (if enabled)
   - Generates response via Azure OpenAI with enriched context

### Frontend Structure (`frontend/src/`)
- **`App.tsx`**: Main chat interface with document upload modal
- **`services/api.ts`**: Axios-based API client for backend communication

### Configuration (`backend/src/core/config.py`)
Key environment variables:

#### Embedding Provider

**IMPORTANT**: Choose your embedding provider based on environment:

- **Development (local)**: Set `EMBEDDING_PROVIDER=local` to use free HuggingFace models
- **Production (Azure)**: Set `EMBEDDING_PROVIDER=azure` to use Azure OpenAI

```bash
# For local development (no Azure costs)
EMBEDDING_PROVIDER=local
LOCAL_EMBEDDING_MODEL=nomic-ai/nomic-embed-multimodal-v1.5

# For production deployment
EMBEDDING_PROVIDER=azure
AZURE_OPENAI_ENDPOINT=...
AZURE_OPENAI_API_KEY=...
```

#### LLM Provider (Chat Completions)

**IMPORTANT**: Choose your LLM provider based on environment:

- **Development (local)**: Set `LLM_PROVIDER=ollama` to use local Ollama models (requires Ollama running locally)
- **Production (Azure)**: Set `LLM_PROVIDER=azure` to use Azure OpenAI

```bash
# For local development with Ollama (ensure Ollama is running: ollama serve)
LLM_PROVIDER=ollama
OLLAMA_MODEL=gemma4:e4b  # or any other Ollama model
OLLAMA_BASE_URL=http://localhost:11434  # default

# For production deployment
LLM_PROVIDER=azure
AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-4
```

**Note**: Vision capabilities (image descriptions) always require Azure OpenAI GPT-4o, even in local mode. Only text-based chat completions use Ollama when `LLM_PROVIDER=ollama`.

#### Azure OpenAI
- `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` (default: text-embedding-ada-002)
- `AZURE_OPENAI_CHAT_DEPLOYMENT` (default: gpt-4)
- `AZURE_OPENAI_VISION_DEPLOYMENT` (default: gpt-4o) - for image descriptions

#### Azure Storage
- `AZURE_STORAGE_CONNECTION_STRING`
- `AZURE_STORAGE_CONTAINER_NAME` (default: documents)
- `AZURE_STORAGE_EMBEDDINGS_CONTAINER` (default: embeddings)

#### Chunking and Retrieval
- `CHUNK_SIZE` (default: 1000)
- `CHUNK_OVERLAP` (default: 200)
- `MAX_RETRIEVED_CHUNKS` (default: 5)
- `EMBEDDING_DIMENSIONS` (default: 1536 for ada-002)

#### FAISS Settings
- `FAISS_INDEX_TYPE` (IndexFlatL2 or IndexIVFFlat)
- `USE_IN_MEMORY_INDEX` (default: True)

#### Hybrid Search (BM25)
- `BM25_ENABLED` (default: True)
- `BM25_K1` (default: 1.2) - term frequency saturation
- `BM25_B` (default: 0.75) - length normalization
- `VECTOR_WEIGHT` (default: 0.7) - weight for vector search in hybrid
- `BM25_WEIGHT` (default: 0.3) - weight for BM25 in hybrid

#### Reranking
- `RERANKER_ENABLED` (default: True)
- `RERANKER_MODEL` (default: cross-encoder/ms-marco-MiniLM-L-6-v2)
- `RERANKER_TOP_K` (default: 10) - retrieve more, then rerank

#### Multimodal Processing
- `MULTIMODAL_ENABLED` (default: True)
- `EXTRACT_IMAGES` (default: True)
- `DESCRIBE_IMAGES` (default: True)
- `EXTRACT_TABLES` (default: True)
- `CHUNK_BY_STRUCTURE` (default: True) - chunk by sections instead of fixed size
- `VISION_MAX_IMAGE_SIZE` (default: 20MB)

#### API
- `API_PREFIX` (default: /api/v1)
- `CORS_ORIGINS` (default: http://localhost:3000, http://localhost:5173)

## Important Notes

- **Vector store persistence**: The FAISS index is in-memory. Embeddings are loaded from blob storage on app startup. After deleting documents, call `POST /api/v1/documents/rebuild-index` to refresh the index.
- **BM25 index persistence**: BM25 index is also persisted to blob storage and loaded on startup.
- **Singleton pattern**: Services are singleton instances instantiated at module level.
- **Async design**: All services use async/await. The `RAGService` and `VisionService` use `AsyncAzureOpenAI` client.
- **Response caching**: The RAG service caches responses by query MD5 hash. Cache can be cleared via `POST /api/v1/chat/clear-cache`.
- **Multimodal processing**: Image descriptions and table summaries are cached in blob storage to avoid reprocessing.
- **Hybrid search**: Vector and BM25 scores are normalized and combined with configurable weights.
- **Reranking**: Cross-encoder model is loaded lazily on first use to avoid startup delay.

## Hybrid Search and Reranking

The system supports three retrieval modes controlled by configuration:

1. **Vector only** (BM25_ENABLED=False, RERANKER_ENABLED=False)
   - Original semantic search using FAISS

2. **Hybrid search** (BM25_ENABLED=True, RERANKER_ENABLED=False)
   - Combines vector and BM25 scores with configurable weights
   - Better for keyword-heavy queries

3. **Hybrid + Reranking** (BM25_ENABLED=True, RERANKER_ENABLED=True)
   - Retrieves top-k results from hybrid search
   - Reranks using cross-encoder model
   - Best quality, higher latency

## Multimodal Processing for SOP Documents

SOP (Standard Operating Procedure) documents often contain:
- Diagrams and flowcharts
- Tables with procedures
- Screenshots
- Structured layouts
- Hierarchical sections (e.g., 1, 1.1, 1.2.3)

The multimodal pipeline handles these by:

1. **Semantic Chunking**: Documents are chunked by section headers (e.g., "1.1 THE PRODUCT CATALOGUE MANAGEMENT TOOL")
   - One chunk per section (no nesting)
   - Preserves section hierarchy (level 1, 2, 3, etc.)
   - Images and tables are associated with sections by page number
   - Better for RAG retrieval - each chunk is a self-contained unit

2. **Image Extraction**: Uses PyMuPDF to extract images from PDFs
   - Filters out black/empty images (vector graphics placeholders)
   - Stores image metadata (page, size, brightness) with each chunk
   - Images can be optionally described using GPT-4o vision

3. **Vision-based Description**: Uses GPT-4o vision to describe:
   - What the image shows
   - Type of image (diagram, table, screenshot, etc.)
   - Any text in the image
   - Key points for searchability

4. **Table Extraction and Summarization**: Extracts tables using pdfplumber
   - Converts tables to markdown format
   - Stores table metadata (page, rows, cols) with each chunk
   - Tables can be optionally summarized using GPT-4o

5. **Enriched Chunk Metadata**: Each chunk includes:
   - Section title and level
   - Page range
   - Associated images (count and metadata)
   - Associated tables (count and metadata)

## Deployment

Infrastructure is defined in `infrastructure/bicep/main.bicep` using Bicep. The deployment provisions:
- Azure Container Apps (backend)
- Azure Static Web Apps (frontend)
- Azure Blob Storage (documents + embeddings containers)

## Semantic Chunking Examples

For a typical 70-page SOP document, semantic chunking produces:

```
Detected 91 section headers:
  [1] 1 BACKGROUND
    [2] 1.1 THE PRODUCT CATALOGUE MANAGEMENT TOOL
    [2] 1.2 STANDARD OPERATING PROCEDURE
  [1] 2 KEY CONCEPT OVERVIEW
    [2] 2.1 GS1 STANDARDS
      [3] 2.2.1 Product-Item Hierarchy
  [1] 3 NPC PROCESSES
    [2] 3.1 ACCESSING THE NPC
      [3] 3.1.1 Logging In

Created 90 chunks:
  - Average size: 930 characters
  - 55 chunks with images (189 images linked)
  - 24 chunks with tables (56 tables linked)
  - Size distribution: 8 tiny, 21 small, 46 good, 13 large, 2 huge
```

**Example chunk:**
```python
{
  "text": "3.3.1 Product Grid & Filtering\nThe NPC has various filters...",
  "metadata": {
    "section": "3.3.1 Product Grid & Filtering",
    "section_level": 3,
    "page_range": "8-10",
    "image_count": 2,
    "images": [{"page": 10, "index": 1, "ext": "jpeg"}, ...],
    "table_count": 4,
    "tables": [{"page": 8, "rows": 2, "cols": 1}, ...]
  }
}
```

See `docs/DEPLOYMENT.md` for full deployment instructions.

## Cost Considerations

### Additional Costs from New Features:

**BM25**: Negligible (pure Python, no API calls)

**Reranking**: One-time model download (~100MB), then local inference

**Local LLM (Ollama)**: Free after initial model download (runs locally)

**Multimodal Processing**:
- Image descriptions: ~$0.01-0.03 per image (GPT-4o vision)
- Table summaries: Uses configured LLM (free with Ollama, or Azure costs)
- For 2000 SOP docs with ~10 images each: ~$200-600 one-time cost (vision only)
- After processing: normal RAG costs apply

### Cost Optimization:
- Set `LLM_PROVIDER=ollama` for free local chat completions (requires Ollama)
- Set `EMBEDDING_PROVIDER=local` for free local embeddings
- Set `DESCRIBE_IMAGES=False` to skip vision processing
- Set `EXTRACT_TABLES=False` to skip table processing
- Set `RERANKER_ENABLED=False` to reduce latency
- Adjust `RERANKER_TOP_K` to balance quality and speed

## Backward Compatibility

All features maintain backward compatibility:
- Set `BM25_ENABLED=False`, `RERANKER_ENABLED=False`, `MULTIMODAL_ENABLED=False` for original behavior
- Existing embeddings and documents continue to work
- BM25 index is built automatically from existing documents on first run
