"""
Reranker Service
Cross-encoder based reranking for improved retrieval quality
"""
import asyncio
from typing import List, Tuple, Optional

from sentence_transformers import CrossEncoder
from core.config import settings


class RerankerService:
    """
    Cross-encoder reranking service
    Improves retrieval quality by re-scoring results using a more powerful model
    """

    def __init__(self):
        self.model: Optional[CrossEncoder] = None
        self.model_name = settings.RERANKER_MODEL

    def _load_model(self) -> None:
        """Lazy load the model"""
        if self.model is None:
            print(f"Loading reranker model: {self.model_name}")
            self.model = CrossEncoder(self.model_name)

    async def rerank(
        self,
        query: str,
        chunks: List,
        k: int = 5
    ) -> List[Tuple]:
        """
        Rerank chunks using cross-encoder

        Args:
            query: User query
            chunks: List of DocumentChunk objects to rerank
            k: Number of top results to return

        Returns:
            List of (chunk, score) tuples
        """
        if not chunks:
            return []

        # Run model inference in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._rerank_sync, query, chunks, k)

    def _rerank_sync(
        self,
        query: str,
        chunks: List,
        k: int
    ) -> List[Tuple]:
        """
        Synchronous reranking implementation

        Args:
            query: User query
            chunks: List of DocumentChunk objects to rerank
            k: Number of top results to return

        Returns:
            List of (chunk, score) tuples
        """
        self._load_model()

        # Prepare query-document pairs
        pairs = [[query, chunk.text] for chunk in chunks]

        # Score pairs
        scores = self.model.predict(pairs)

        # Sort by score and return top k
        scored_chunks = list(zip(chunks, scores))
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        return scored_chunks[:k]


# Singleton instance
reranker_service = RerankerService()
