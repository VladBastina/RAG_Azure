"""
FAISS Vector Store Service
In-memory vector search using FAISS - replaces Azure AI Search for cost savings
"""
import faiss
import numpy as np
from typing import List, Dict, Tuple, Optional
import pickle

from core.config import settings


class DocumentChunk:
    """Represents a chunk of a document with its embedding"""

    def __init__(self, text: str, doc_id: str, chunk_index: int, metadata: dict = None):
        self.text = text
        self.doc_id = doc_id
        self.chunk_index = chunk_index
        self.metadata = metadata or {}


class VectorStore:
    """
    FAISS-based vector store for similarity search
    """

    def __init__(self, dimension: int = 1536):
        self.dimension = dimension
        self.index: Optional[faiss.Index] = None
        self.chunks: List[DocumentChunk] = []
        self._initialize_index()

    def _initialize_index(self):
        """Initialize the FAISS index based on configuration"""
        if settings.FAISS_INDEX_TYPE == "IndexFlatL2":
            # Simple exact search - good for < 100K vectors
            self.index = faiss.IndexFlatL2(self.dimension)
        elif settings.FAISS_INDEX_TYPE == "IndexIVFFlat":
            # Approximate search - better for larger datasets
            quantizer = faiss.IndexFlatL2(self.dimension)
            self.index = faiss.IndexIVFFlat(
                quantizer, self.dimension, 100  # nlist = 100 clusters
            )
        else:
            self.index = faiss.IndexFlatL2(self.dimension)

    def add_chunks(
        self, chunks: List[DocumentChunk], embeddings: List[List[float]]
    ) -> None:
        """
        Add document chunks with their embeddings to the index

        Args:
            chunks: List of DocumentChunk objects
            embeddings: List of embedding vectors
        """
        if not embeddings:
            return

        # Convert embeddings to numpy array
        embeddings_array = np.array(embeddings, dtype=np.float32)

        # Add to FAISS index
        if settings.FAISS_INDEX_TYPE == "IndexIVFFlat" and not self.index.is_trained:
            self.index.train(embeddings_array)

        self.index.add(embeddings_array)

        # Store chunks
        start_idx = len(self.chunks)
        self.chunks.extend(chunks)

    def search(
        self, query_embedding: List[float], k: int = 5
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        Search for similar chunks

        Args:
            query_embedding: Embedding of the query
            k: Number of results to return

        Returns:
            List of (chunk, score) tuples
        """
        if self.index.ntotal == 0:
            return []

        query_vector = np.array([query_embedding], dtype=np.float32)

        # Search
        distances, indices = self.index.search(query_vector, k)

        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.chunks) and idx >= 0:
                results.append((self.chunks[idx], float(distance)))

        return results

    def search_hybrid(
        self,
        query_embedding: List[float],
        bm25_results: List[Tuple[str, int, float]],
        k: int = 5
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        Combine vector and BM25 search results with weighted scoring

        Args:
            query_embedding: Embedding of the query
            bm25_results: List of (doc_id, chunk_index, score) tuples from BM25
            k: Number of results to return

        Returns:
            List of (chunk, combined_score) tuples
        """
        if self.index.ntotal == 0:
            return []

        # Get vector search results (retrieve more for hybrid)
        query_vector = np.array([query_embedding], dtype=np.float32)
        distances, indices = self.index.search(query_vector, k * 2)

        # Normalize vector scores (convert distance to similarity, normalize 0-1)
        vector_scores: dict[Tuple[str, int], float] = {}
        max_dist = max(distances[0]) if len(distances[0]) > 0 else 1
        for idx, distance in zip(indices[0], distances[0]):
            if 0 <= idx < len(self.chunks):
                # Convert distance to similarity and normalize
                similarity = 1 - (distance / (max_dist + 1e-6))
                key = (self.chunks[idx].doc_id, self.chunks[idx].chunk_index)
                vector_scores[key] = similarity

        # Normalize BM25 scores
        bm25_scores: dict[Tuple[str, int], float] = {}
        if bm25_results:
            max_bm25 = max(score for _, _, score in bm25_results) if bm25_results else 1
            if max_bm25 > 0:
                for doc_id, idx, score in bm25_results:
                    bm25_scores[(doc_id, idx)] = score / max_bm25

        # Combine scores with weights
        combined: dict[Tuple[str, int], float] = {}
        for key, v_score in vector_scores.items():
            b_score = bm25_scores.get(key, 0)
            combined[key] = (
                settings.VECTOR_WEIGHT * v_score +
                settings.BM25_WEIGHT * b_score
            )

        # Sort and return top k
        sorted_results = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:k]

        # Find and return the actual chunks with their combined scores
        results = []
        for (doc_id, chunk_idx), score in sorted_results:
            # Find the chunk with matching doc_id and chunk_index
            for chunk in self.chunks:
                if chunk.doc_id == doc_id and chunk.chunk_index == chunk_idx:
                    results.append((chunk, score))
                    break

        return results

    def save(self, filepath: str) -> None:
        """Save the index and chunks to disk"""
        faiss.write_index(self.index, f"{filepath}.index")
        with open(f"{filepath}.chunks", "wb") as f:
            pickle.dump(self.chunks, f)

    def load(self, filepath: str) -> None:
        """Load the index and chunks from disk"""
        self.index = faiss.read_index(f"{filepath}.index")
        with open(f"{filepath}.chunks", "rb") as f:
            self.chunks = pickle.load(f)

    def clear(self) -> None:
        """Clear all data from the store"""
        self._initialize_index()
        self.chunks = []

    @property
    def size(self) -> int:
        """Return the number of chunks in the store"""
        return len(self.chunks)


# Singleton instance - use dimensions based on embedding provider
vector_store = VectorStore(dimension=settings.get_embedding_dimensions())
