"""
Document API Routes
Handle document upload, listing, and deletion
"""
from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List
import uuid

from models.schemas import DocumentUploadResponse, DocumentInfo
from services.rag import rag_service
from services.storage import storage_service

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and index a document for RAG

    Supports: PDF, DOCX, TXT
    """
    # Validate file type
    allowed_extensions = ["pdf", "docx", "txt"]
    extension = file.filename.split(".")[-1].lower() if file.filename else ""

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}",
        )

    # Read file content
    content = await file.read()

    # Generate unique document ID
    doc_id = f"{extension}_{uuid.uuid4().hex[:8]}"

    # Upload to blob storage
    await storage_service.upload_document(file.filename, content)

    # Index the document
    result = await rag_service.index_document(
        content=content,
        filename=file.filename,
        doc_id=doc_id,
        metadata={"size": len(content)},
    )

    return result


@router.get("/", response_model=List[str])
async def list_documents():
    """List all indexed documents"""
    return await storage_service.list_documents()


@router.delete("/{filename}")
async def delete_document(filename: str):
    """
    Delete a document from storage and index
    Note: This only removes from blob storage. Index rebuilding requires a separate operation.
    """
    success = await storage_service.delete_document(filename)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"status": "deleted", "filename": filename}


@router.post("/rebuild-index")
async def rebuild_index():
    """
    Rebuild the vector index from all stored embeddings
    Use this after deleting documents or to refresh the index
    """
    from services.vector_store import vector_store
    from services.storage import storage_service

    # Clear current index
    vector_store.clear()

    # Load all embeddings
    all_embeddings = await storage_service.list_all_embeddings()

    chunks_rebuilt = 0
    for emb_data in all_embeddings:
        from services.vector_store import DocumentChunk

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
        chunks_rebuilt += len(chunks)

    return {"status": "rebuilt", "chunks_count": chunks_rebuilt}
