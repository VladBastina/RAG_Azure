"""
RAG Service
Combines retrieval and generation for the complete RAG pipeline
Supports multimodal processing for SOP documents with images and tables
"""
from typing import List, Dict, Optional
import hashlib
import base64

from core.config import settings
from services.embeddings import embedding_service
from services.vector_store import VectorStore, DocumentChunk
from services.document_processor import document_processor, TextChunk
from services.storage import storage_service
from services.llm_service import llm_service


class RAGService:
    """
    Retrieval-Augmented Generation service
    Handles document indexing, retrieval, and response generation
    """

    def __init__(self):
        self.llm = llm_service
        self.vector_store: Optional[VectorStore] = None
        self._cache: Dict[str, str] = {}

    async def initialize_store(self, store: VectorStore):
        """Set the vector store to use for retrieval"""
        self.vector_store = store

    async def index_document(
        self, content: bytes, filename: str, doc_id: str, metadata: dict = None
    ) -> Dict:
        """
        Index a document with page-level multimodal processing for SOPs

        For SOP documents with vector graphics, uses page-level rendering
        instead of extracting individual images

        Args:
            content: File content as bytes
            filename: Name of the file
            doc_id: Unique document identifier
            metadata: Optional metadata

        Returns:
            Dictionary with indexing results
        """
        # Step 1: Parse document
        parsed_doc = document_processor.parse_document(content, filename)
        pages = parsed_doc.get("pages", [])

        # Step 2: Process pages with vision model if enabled
        page_descriptions = {}
        if settings.MULTIMODAL_ENABLED and settings.DESCRIBE_IMAGES and pages:
            from services.vision_service import vision_service

            # Only process pages with significant visual content
            visual_pages = [p for p in pages if p.get("has_visuals", False)]

            for page_info in visual_pages[:10]:  # Limit to first 10 visual pages
                try:
                    page_num = page_info["page"]
                    # Render the page as an image
                    page_img_data = document_processor.render_page_as_image(content, page_num)

                    if page_img_data:
                        description = await vision_service.describe_page(
                            page_img_data,
                            page_num,
                            context=filename
                        )
                        page_descriptions[page_num] = description
                except Exception as e:
                    print(f"Warning: Could not describe page {page_info['page']}: {e}")

            # Save page descriptions
            if page_descriptions:
                await storage_service.save_image_descriptions(doc_id, page_descriptions)
        else:
            # Try to load existing descriptions
            page_descriptions = await storage_service.load_image_descriptions(doc_id) or {}

        # Step 3: Process document with enrichments
        chunks = document_processor.process_document(
            content, filename, doc_id, metadata,
            image_descriptions=page_descriptions if page_descriptions else None,
            table_summaries=None
        )

        # Step 4: Generate embeddings
        texts = [chunk.text for chunk in chunks]
        embeddings = await embedding_service.embed_texts(texts)

        # Step 5: Create DocumentChunk objects
        doc_chunks = [
            DocumentChunk(
                text=chunk.text,
                doc_id=doc_id,
                chunk_index=chunk.index,
                metadata=chunk.metadata,
            )
            for chunk in chunks
        ]

        # Step 6: Add to vector store
        self.vector_store.add_chunks(doc_chunks, embeddings)

        # Step 7: Save embeddings to blob storage
        embeddings_data = {
            "doc_id": doc_id,
            "filename": filename,
            "chunks": [
                {
                    "text": chunk.text,
                    "index": chunk.chunk_index,
                    "embedding": emb,
                    "metadata": chunk.metadata,
                }
                for chunk, emb in zip(doc_chunks, embeddings)
            ],
        }
        await storage_service.save_embeddings(doc_id, embeddings_data)

        # Step 8: Update BM25 index if enabled
        if settings.BM25_ENABLED:
            from services.bm25_service import bm25_service

            bm25_service.index_chunks(doc_chunks)
            await storage_service.save_bm25_index(bm25_service)

        return {
            "doc_id": doc_id,
            "filename": filename,
            "chunks_count": len(chunks),
            "pages_processed": len(page_descriptions),
            "status": "indexed",
        }

    async def retrieve(self, query: str, k: int = None) -> List[DocumentChunk]:
        """
        Retrieve relevant chunks for a query with BM25 and reranking support

        Args:
            query: Search query
            k: Number of chunks to retrieve

        Returns:
            List of relevant DocumentChunk objects
        """
        k = k or settings.MAX_RETRIEVED_CHUNKS

        # Generate query embedding
        query_embedding = await embedding_service.embed_text(query)

        # Retrieve based on configuration
        if settings.BM25_ENABLED and settings.RERANKER_ENABLED:
            # Hybrid search + rerank
            from services.bm25_service import bm25_service
            from services.reranker_service import reranker_service

            retrieval_k = settings.RERANKER_TOP_K
            bm25_results = bm25_service.search(query, k=retrieval_k)
            results = self.vector_store.search_hybrid(query_embedding, bm25_results, k=retrieval_k)

            # Rerank top results
            chunks_for_rerank = [chunk for chunk, _ in results]
            reranked = await reranker_service.rerank(query, chunks_for_rerank, k=k)
            return [chunk for chunk, _ in reranked]

        elif settings.BM25_ENABLED:
            # Hybrid search only
            from services.bm25_service import bm25_service

            bm25_results = bm25_service.search(query, k=k)
            results = self.vector_store.search_hybrid(query_embedding, bm25_results, k=k)
            return [chunk for chunk, _ in results]

        else:
            # Vector search only (original behavior)
            results = self.vector_store.search(query_embedding, k)
            return [chunk for chunk, _ in results]

    async def generate(
        self,
        query: str,
        context_chunks: List[DocumentChunk],
        conversation_history: List[Dict] = None,
    ) -> str:
        """
        Generate a response using retrieved context
        Handles multimodal context with image descriptions and table summaries

        Args:
            query: User query
            context_chunks: Retrieved document chunks
            conversation_history: Optional conversation history

        Returns:
            Generated response
        """
        # Build context from chunks
        context_parts = []
        for chunk in context_chunks:
            filename = chunk.metadata.get('filename', 'unknown')
            page = chunk.metadata.get('page', '')
            location = f" (page {page})" if page else ""

            context_parts.append(f"[Document: {filename}{location}]")
            context_parts.append(chunk.text)

        context = "\n\n".join(context_parts)

        # Build messages
        system_message = """You are a helpful AI assistant. Answer the user's question naturally and conversationally using the provided context as background information.

Guidelines:
- Answer in a natural, conversational way - like a helpful colleague
- Draw information from the context but don't just copy-paste
- Explain things in your own words
- If the context doesn't have the answer, say so honestly
- Keep it clear and concise
- You can reference the document name if relevant"""

        messages = [{"role": "system", "content": system_message}]

        # Add conversation history
        if conversation_history:
            messages.extend(conversation_history[:-1])  # Exclude the current query

        # Add current query with context (more natural format)
        user_message = f"""Here's some relevant information from the documents:

{context}

Question: {query}

Please help answer this based on the information above."""
        messages.append({"role": "user", "content": user_message})

        # Generate response
        response = await self.llm.chat_completion(
            messages=messages,
            temperature=0.8,
            max_tokens=1000,
        )

        return response

    async def ask(
        self,
        query: str,
        conversation_history: List[Dict] = None,
        use_cache: bool = True,
    ) -> Dict:
        """
        Complete RAG pipeline: retrieve and generate

        Args:
            query: User question
            conversation_history: Optional conversation history
            use_cache: Whether to use response caching

        Returns:
            Dictionary with response and metadata
        """
        # Check cache
        cache_key = hashlib.md5(query.encode()).hexdigest()
        if use_cache and cache_key in self._cache:
            return {"response": self._cache[cache_key], "cached": True}

        # Retrieve relevant chunks
        context_chunks = await self.retrieve(query)

        # Generate response
        response = await self.generate(query, context_chunks, conversation_history)

        # Cache response
        if use_cache:
            self._cache[cache_key] = response

        return {
            "response": response,
            "sources": [
                {
                    "filename": chunk.metadata.get("filename"),
                    "doc_id": chunk.doc_id,
                    "chunk_index": chunk.chunk_index,
                }
                for chunk in context_chunks
            ],
            "cached": False,
        }

    def clear_cache(self):
        """Clear the response cache"""
        self._cache.clear()


# Singleton instance
rag_service = RAGService()
