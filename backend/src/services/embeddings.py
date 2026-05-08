"""
Embedding Service - Supports Azure OpenAI, Local HuggingFace, and Multimodal models

Providers:
  - azure: Azure OpenAI (text-embedding-ada-002) - Production
  - local: HuggingFace sentence-transformers - Development
  - multimodal: Nomic Embed Multimodal 7B - Visual document retrieval (GPU required)
"""
from openai import AsyncAzureOpenAI
from typing import List, Optional, Union
import numpy as np
import torch
from PIL import Image

from core.config import settings


class LocalEmbeddingService:
    """Local embedding service using HuggingFace transformers"""

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = settings.LOCAL_EMBEDDING_DEVICE
        self.dimensions = settings.LOCAL_EMBEDDING_DIMENSIONS
        self._load_model()

    def _load_model(self):
        """Lazy load the model on first use"""
        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer
                print(f"Loading local embedding model: {settings.LOCAL_EMBEDDING_MODEL}")
                self.model = SentenceTransformer(
                    settings.LOCAL_EMBEDDING_MODEL,
                    device=self.device
                )
                print(f"Model loaded successfully on {self.device}")
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required for local embeddings. "
                    "Install with: pip install sentence-transformers"
                )
            except Exception as e:
                raise RuntimeError(f"Failed to load local embedding model: {e}")

    async def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text

        Args:
            text: Input text to embed

        Returns:
            List of float values representing the embedding
        """
        self._load_model()
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batch

        Args:
            texts: List of input texts to embed

        Returns:
            List of embeddings
        """
        self._load_model()
        batch_size = settings.LOCAL_EMBEDDING_BATCH_SIZE
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            embeddings = self.model.encode(
                batch,
                convert_to_numpy=True,
                batch_size=len(batch),
                show_progress_bar=False
            )
            all_embeddings.extend(embeddings.tolist())

        return all_embeddings

    def embed_text_sync(self, text: str) -> List[float]:
        """Synchronous version of embed_text for non-async contexts"""
        self._load_model()
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()


class AzureEmbeddingService:
    """Azure OpenAI embedding service"""

    def __init__(self):
        self.client = AsyncAzureOpenAI(
            api_key=settings.AZURE_OPENAI_API_KEY,
            api_version=settings.AZURE_OPENAI_API_VERSION,
            azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
        )
        self.deployment = settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT
        self.dimensions = settings.EMBEDDING_DIMENSIONS

    async def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text

        Args:
            text: Input text to embed

        Returns:
            List of float values representing the embedding
        """
        response = await self.client.embeddings.create(
            input=text,
            model=settings.AZURE_OPENAI_EMBEDDING_MODEL,
            dimensions=self.dimensions,
        )
        return response.data[0].embedding

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batch

        Args:
            texts: List of input texts to embed

        Returns:
            List of embeddings
        """
        # Process in batches to avoid rate limits
        batch_size = 100
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = await self.client.embeddings.create(
                input=batch,
                model=settings.AZURE_OPENAI_EMBEDDING_MODEL,
                dimensions=self.dimensions,
            )
            embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(embeddings)

        return all_embeddings

    def embed_text_sync(self, text: str) -> List[float]:
        """Synchronous version of embed_text for non-async contexts"""
        import openai

        client = openai.AzureOpenAI(
            api_key=settings.AZURE_OPENAI_API_KEY,
            api_version=settings.AZURE_OPENAI_API_VERSION,
            azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
        )

        response = client.embeddings.create(
            input=text,
            model=settings.AZURE_OPENAI_EMBEDDING_MODEL,
            dimensions=self.dimensions,
        )
        return response.data[0].embedding


class MultimodalEmbeddingService:
    """
    Multimodal embedding service using Nomic Embed Multimodal 7B

    This service supports both text and image embeddings using a unified model.
    Requires GPU (CUDA or MPS for Apple Silicon).

    Uses the ColPali architecture for visual document retrieval.
    """

    def __init__(self):
        self.model = None
        self.processor = None
        self.device = settings.MULTIMODAL_DEVICE  # "cuda", "mps", or "cpu"
        self.model_name = settings.MULTIMODAL_EMBEDDING_MODEL
        self.dimensions = settings.MULTIMODAL_EMBEDDING_DIMENSIONS

    def _load_model(self):
        """Lazy load the model on first use"""
        if self.model is None:
            try:
                from transformers.utils.import_utils import is_flash_attn_2_available
                from colpali_engine.models import BiQwen2_5, BiQwen2_5_Processor

                print(f"Loading multimodal embedding model: {self.model_name}")

                # Check for GPU availability
                if self.device == "cpu":
                    print("WARNING: Using CPU for multimodal embeddings. This will be very slow.")
                    print("Consider using a GPU with CUDA or MPS for Apple Silicon.")

                # Set attention implementation
                attn_impl = "flash_attention_2" if is_flash_attn_2_available() else None

                # Load model
                self.model = BiQwen2_5.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.bfloat16,
                    device_map=self.device,
                    attn_implementation=attn_impl,
                ).eval()

                # Load processor
                self.processor = BiQwen2_5_Processor.from_pretrained(self.model_name)

                print(f"Model loaded successfully on {self.device}")

            except ImportError as e:
                raise ImportError(
                    "colpali is required for multimodal embeddings. "
                    "Install with: pip install git+https://github.com/illuin-tech/colpali.git"
                )
            except Exception as e:
                raise RuntimeError(f"Failed to load multimodal embedding model: {e}")

    async def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text query

        Args:
            text: Input text query to embed

        Returns:
            List of float values representing the embedding
        """
        self._load_model()

        batch_queries = self.processor.process_queries([text]).to(self.model.device)

        with torch.no_grad():
            query_embeddings = self.model(**batch_queries)

        # Convert to list of floats
        embedding = query_embeddings[0].cpu().float().numpy().flatten().tolist()
        return embedding

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple text queries in batch

        Args:
            texts: List of input texts to embed

        Returns:
            List of embeddings
        """
        self._load_model()

        batch_queries = self.processor.process_queries(texts).to(self.model.device)

        with torch.no_grad():
            query_embeddings = self.model(**batch_queries)

        # Convert to list of lists
        embeddings = [
            emb.cpu().float().numpy().flatten().tolist()
            for emb in query_embeddings
        ]
        return embeddings

    async def embed_image(self, image: Union[Image.Image, str]) -> List[float]:
        """
        Generate embedding for a single image

        Args:
            image: PIL Image or path to image file

        Returns:
            List of float values representing the embedding
        """
        self._load_model()

        # Load image if path is provided
        if isinstance(image, str):
            image = Image.open(image)

        batch_images = self.processor.process_images([image]).to(self.model.device)

        with torch.no_grad():
            image_embeddings = self.model(**batch_images)

        # Convert to list of floats
        embedding = image_embeddings[0].cpu().float().numpy().flatten().tolist()
        return embedding

    async def embed_images(self, images: List[Union[Image.Image, str]]) -> List[List[float]]:
        """
        Generate embeddings for multiple images in batch

        Args:
            images: List of PIL Images or paths to image files

        Returns:
            List of embeddings
        """
        self._load_model()

        # Load images if paths are provided
        pil_images = []
        for img in images:
            if isinstance(img, str):
                pil_images.append(Image.open(img))
            else:
                pil_images.append(img)

        batch_images = self.processor.process_images(pil_images).to(self.model.device)

        with torch.no_grad():
            image_embeddings = self.model(**batch_images)

        # Convert to list of lists
        embeddings = [
            emb.cpu().float().numpy().flatten().tolist()
            for emb in image_embeddings
        ]
        return embeddings

    def embed_text_sync(self, text: str) -> List[float]:
        """Synchronous version of embed_text for non-async contexts"""
        self._load_model()

        batch_queries = self.processor.process_queries([text]).to(self.model.device)

        with torch.no_grad():
            query_embeddings = self.model(**batch_queries)

        embedding = query_embeddings[0].cpu().float().numpy().flatten().tolist()
        return embedding

    def score(
        self,
        query_embeddings: List[List[float]],
        image_embeddings: List[List[float]]
    ) -> np.ndarray:
        """
        Score query embeddings against image embeddings

        Args:
            query_embeddings: List of query embeddings (raw from model)
            image_embeddings: List of image embeddings (raw from model)

        Returns:
            2D numpy array of scores (queries x images)
        """
        self._load_model()

        # Convert to tensors - the embeddings from model are already tensors
        # We need to handle them as ColPali format [batch, n_vectors, dim]
        query_tensors = [torch.tensor(emb, dtype=torch.bfloat16) for emb in query_embeddings]
        image_tensors = [torch.tensor(emb, dtype=torch.bfloat16) for emb in image_embeddings]

        # Ensure 3D shape: [batch, n_vectors, dim]
        query_tensors = [q.unsqueeze(0) if q.dim() == 2 else q for q in query_tensors]
        image_tensors = [i.unsqueeze(0) if i.dim() == 2 else i for i in image_tensors]

        # Use processor's scoring function
        scores = self.processor.score(
            list(torch.unbind(torch.stack(query_tensors))),
            list(torch.unbind(torch.stack(image_tensors)))
        )

        return scores.cpu().numpy()


class EmbeddingService:
    """Unified embedding service that delegates to the appropriate provider"""

    def __init__(self):
        self.provider = settings.EMBEDDING_PROVIDER.lower()
        self.dimensions = settings.get_embedding_dimensions()

        if self.provider == "local":
            print("Initializing Local Embedding Service (development mode)")
            self._service = LocalEmbeddingService()
        elif self.provider == "azure":
            print("Initializing Azure OpenAI Embedding Service (production mode)")
            self._service = AzureEmbeddingService()
        elif self.provider == "multimodal":
            print("Initializing Multimodal Embedding Service (Nomic Embed 7B)")
            self._service = MultimodalEmbeddingService()
        else:
            raise ValueError(
                f"Invalid EMBEDDING_PROVIDER: {self.provider}. "
                "Must be 'local', 'azure', or 'multimodal'."
            )

    async def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text"""
        return await self._service.embed_text(text)

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts in batch"""
        return await self._service.embed_texts(texts)

    def embed_text_sync(self, text: str) -> List[float]:
        """Synchronous version of embed_text for non-async contexts"""
        return self._service.embed_text_sync(text)

    @property
    def is_multimodal(self) -> bool:
        """Check if the current provider supports multimodal embeddings"""
        return self.provider == "multimodal"


# Singleton instance
embedding_service = EmbeddingService()
