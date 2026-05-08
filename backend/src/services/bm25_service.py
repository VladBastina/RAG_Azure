"""
BM25 Service
Keyword-based retrieval using rank-bm25 for hybrid search
"""
import re
import pickle
from typing import List, Tuple, Optional

from rank_bm25 import BM25Okapi
from core.config import settings


class BM25Service:
    """
    BM25-based keyword search service
    Complements vector search with traditional term-frequency search
    """

    def __init__(self):
        self.bm25_index: Optional[BM25Okapi] = None
        self.documents: List[Tuple[str, int, str]] = []  # (doc_id, chunk_index, text)
        self.tokenized_docs: List[List[str]] = []

    def index_chunks(self, chunks: List) -> None:
        """
        Build BM25 index from document chunks

        Args:
            chunks: List of DocumentChunk objects
        """
        self.documents = [(chunk.doc_id, chunk.chunk_index, chunk.text) for chunk in chunks]
        self.tokenized_docs = [self._tokenize(doc[2]) for doc in self.documents]
        self.bm25_index = BM25Okapi(self.tokenized_docs, k1=settings.BM25_K1, b=settings.BM25_B)

    def search(self, query: str, k: int = 10) -> List[Tuple[str, int, float]]:
        """
        Search using BM25

        Args:
            query: Search query string
            k: Number of results to return

        Returns:
            List of (doc_id, chunk_index, score) tuples
        """
        if not self.bm25_index:
            return []

        tokenized_query = self._tokenize(query)
        scores = self.bm25_index.get_scores(tokenized_query)

        # Get top k indices
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [
            (self.documents[i][0], self.documents[i][1], float(scores[i]))
            for i in top_indices
            if scores[i] > 0
        ]

    def _tokenize(self, text: str) -> List[str]:
        """
        Simple tokenization for BM25

        Args:
            text: Text to tokenize

        Returns:
            List of tokens
        """
        return re.findall(r'\w+', text.lower())

    def clear(self) -> None:
        """Clear the index"""
        self.bm25_index = None
        self.documents = []
        self.tokenized_docs = []

    def save_state(self) -> bytes:
        """
        Serialize BM25 state for storage

        Returns:
            Pickled state as bytes
        """
        state = {
            'documents': self.documents,
            'tokenized_docs': self.tokenized_docs,
        }
        return pickle.dumps(state)

    def load_state(self, data: bytes) -> None:
        """
        Deserialize BM25 state from storage

        Args:
            data: Pickled state bytes
        """
        state = pickle.loads(data)
        self.documents = state['documents']
        self.tokenized_docs = state['tokenized_docs']
        if self.tokenized_docs:
            self.bm25_index = BM25Okapi(self.tokenized_docs, k1=settings.BM25_K1, b=settings.BM25_B)

    @property
    def size(self) -> int:
        """Return the number of documents in the index"""
        return len(self.documents)


# Singleton instance
bm25_service = BM25Service()
