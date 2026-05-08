"""
Storage Service - Supports Azure Blob Storage and local file storage for development
Handles document and embedding storage
"""
from azure.storage.blob import BlobServiceClient, ContainerClient
from azure.core.exceptions import AzureError
from typing import List, Optional
import io
import json
import os
from pathlib import Path

from core.config import settings


class LocalStorageService:
    """Local file-based storage for development without Azure"""

    def __init__(self):
        # Create storage directories
        self.base_dir = Path(".storage")
        self.docs_dir = self.base_dir / "documents"
        self.embeddings_dir = self.base_dir / "embeddings"

        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings_dir.mkdir(parents=True, exist_ok=True)

    async def upload_document(self, filename: str, content: bytes) -> str:
        """Upload a document to local storage"""
        file_path = self.docs_dir / filename
        file_path.write_bytes(content)
        return f"file://{file_path}"

    async def download_document(self, filename: str) -> Optional[bytes]:
        """Download a document from local storage"""
        file_path = self.docs_dir / filename
        if file_path.exists():
            return file_path.read_bytes()
        return None

    async def list_documents(self) -> List[str]:
        """List all documents in storage"""
        return [f.name for f in self.docs_dir.iterdir() if f.is_file()]

    async def delete_document(self, filename: str) -> bool:
        """Delete a document from storage"""
        file_path = self.docs_dir / filename
        if file_path.exists():
            file_path.unlink()
            return True
        return False

    async def save_embeddings(self, doc_id: str, embeddings_data: dict) -> bool:
        """Save embeddings for a document"""
        file_path = self.embeddings_dir / f"{doc_id}.json"
        try:
            file_path.write_text(json.dumps(embeddings_data), encoding="utf-8")
            return True
        except Exception:
            return False

    async def load_embeddings(self, doc_id: str) -> Optional[dict]:
        """Load embeddings for a document"""
        file_path = self.embeddings_dir / f"{doc_id}.json"
        if file_path.exists():
            return json.loads(file_path.read_text(encoding="utf-8"))
        return None

    async def list_all_embeddings(self) -> List[dict]:
        """Load all embeddings from storage"""
        all_embeddings = []
        for file_path in self.embeddings_dir.glob("*.json"):
            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
                all_embeddings.append(data)
            except Exception:
                continue
        return all_embeddings

    async def save_bm25_index(self, bm25_service) -> bool:
        """Save BM25 index to local storage"""
        try:
            data = bm25_service.save_state()
            file_path = self.embeddings_dir / "bm25_index.pkl"
            file_path.write_bytes(data)
            return True
        except Exception:
            return False

    async def load_bm25_index(self) -> Optional[bytes]:
        """Load BM25 index from local storage"""
        file_path = self.embeddings_dir / "bm25_index.pkl"
        if file_path.exists():
            return file_path.read_bytes()
        return None

    async def save_image_descriptions(self, doc_id: str, descriptions: dict) -> bool:
        """Save image descriptions for a document"""
        file_path = self.embeddings_dir / f"{doc_id}_images.json"
        try:
            file_path.write_text(json.dumps(descriptions), encoding="utf-8")
            return True
        except Exception:
            return False

    async def load_image_descriptions(self, doc_id: str) -> Optional[dict]:
        """Load image descriptions for a document"""
        file_path = self.embeddings_dir / f"{doc_id}_images.json"
        if file_path.exists():
            return json.loads(file_path.read_text(encoding="utf-8"))
        return None

    async def save_table_summaries(self, doc_id: str, summaries: dict) -> bool:
        """Save table summaries for a document"""
        file_path = self.embeddings_dir / f"{doc_id}_tables.json"
        try:
            file_path.write_text(json.dumps(summaries), encoding="utf-8")
            return True
        except Exception:
            return False

    async def load_table_summaries(self, doc_id: str) -> Optional[dict]:
        """Load table summaries for a document"""
        file_path = self.embeddings_dir / f"{doc_id}_tables.json"
        if file_path.exists():
            return json.loads(file_path.read_text(encoding="utf-8"))
        return None


class BlobStorageService:
    """Service for interacting with Azure Blob Storage"""

    def __init__(self):
        self.blob_service_client = BlobServiceClient.from_connection_string(
            settings.AZURE_STORAGE_CONNECTION_STRING
        )
        self._ensure_containers()

    def _ensure_containers(self):
        """Ensure required containers exist"""
        containers = [
            settings.AZURE_STORAGE_CONTAINER_NAME,
            settings.AZURE_STORAGE_EMBEDDINGS_CONTAINER,
        ]
        for container in containers:
            try:
                self.blob_service_client.create_container(container)
            except AzureError:
                pass  # Container already exists

    async def upload_document(self, filename: str, content: bytes) -> str:
        """
        Upload a document to blob storage

        Args:
            filename: Name of the file
            content: File content as bytes

        Returns:
            Blob URL
        """
        container_client = self.blob_service_client.get_container_client(
            settings.AZURE_STORAGE_CONTAINER_NAME
        )
        blob_client = container_client.get_blob_client(filename)
        await blob_client.upload_blob(content, overwrite=True)
        return blob_client.url

    async def download_document(self, filename: str) -> Optional[bytes]:
        """Download a document from blob storage"""
        container_client = self.blob_service_client.get_container_client(
            settings.AZURE_STORAGE_CONTAINER_NAME
        )
        blob_client = container_client.get_blob_client(filename)
        try:
            download = await blob_client.download_blob()
            return await download.readall()
        except AzureError:
            return None

    async def list_documents(self) -> List[str]:
        """List all documents in storage"""
        container_client = self.blob_service_client.get_container_client(
            settings.AZURE_STORAGE_CONTAINER_NAME
        )
        blobs = container_client.list_blobs()
        return [blob.name for blob in blobs]

    async def delete_document(self, filename: str) -> bool:
        """Delete a document from storage"""
        container_client = self.blob_service_client.get_container_client(
            settings.AZURE_STORAGE_CONTAINER_NAME
        )
        blob_client = container_client.get_blob_client(filename)
        try:
            await blob_client.delete_blob()
            return True
        except AzureError:
            return False

    # Embedding-specific methods
    async def save_embeddings(self, doc_id: str, embeddings_data: dict) -> bool:
        """
        Save embeddings for a document

        Args:
            doc_id: Document identifier
            embeddings_data: Dictionary with embeddings metadata
        """
        container_client = self.blob_service_client.get_container_client(
            settings.AZURE_STORAGE_EMBEDDINGS_CONTAINER
        )
        blob_client = container_client.get_blob_client(f"{doc_id}.json")
        try:
            content = json.dumps(embeddings_data).encode("utf-8")
            await blob_client.upload_blob(content, overwrite=True)
            return True
        except AzureError:
            return False

    async def load_embeddings(self, doc_id: str) -> Optional[dict]:
        """Load embeddings for a document"""
        container_client = self.blob_service_client.get_container_client(
            settings.AZURE_STORAGE_EMBEDDINGS_CONTAINER
        )
        blob_client = container_client.get_blob_client(f"{doc_id}.json")
        try:
            download = await blob_client.download_blob()
            content = await download.readall()
            return json.loads(content.decode("utf-8"))
        except AzureError:
            return None

    async def list_all_embeddings(self) -> List[dict]:
        """Load all embeddings from storage (for index rebuilding)"""
        container_client = self.blob_service_client.get_container_client(
            settings.AZURE_STORAGE_EMBEDDINGS_CONTAINER
        )
        blobs = container_client.list_blobs()
        all_embeddings = []

        for blob in blobs:
            blob_client = container_client.get_blob_client(blob.name)
            try:
                download = await blob_client.download_blob()
                content = await download.readall()
                data = json.loads(content.decode("utf-8"))
                all_embeddings.append(data)
            except AzureError:
                continue

        return all_embeddings

    async def save_bm25_index(self, bm25_service) -> bool:
        """
        Save BM25 index to blob storage

        Args:
            bm25_service: BM25Service instance to save

        Returns:
            True if successful, False otherwise
        """
        try:
            data = bm25_service.save_state()
            container_client = self.blob_service_client.get_container_client(
                settings.AZURE_STORAGE_EMBEDDINGS_CONTAINER
            )
            blob_client = container_client.get_blob_client("bm25_index.pkl")
            await blob_client.upload_blob(data, overwrite=True)
            return True
        except AzureError:
            return False

    async def load_bm25_index(self) -> Optional[bytes]:
        """
        Load BM25 index from blob storage

        Returns:
            BM25 index data as bytes, or None if not found
        """
        try:
            container_client = self.blob_service_client.get_container_client(
                settings.AZURE_STORAGE_EMBEDDINGS_CONTAINER
            )
            blob_client = container_client.get_blob_client("bm25_index.pkl")
            download = await blob_client.download_blob()
            return await download.readall()
        except AzureError:
            return None

    # Multimodal storage methods
    async def save_image_descriptions(self, doc_id: str, descriptions: dict) -> bool:
        """
        Save image descriptions for a document

        Args:
            doc_id: Document identifier
            descriptions: Dictionary mapping image keys to descriptions

        Returns:
            True if successful, False otherwise
        """
        try:
            container_client = self.blob_service_client.get_container_client(
                settings.AZURE_STORAGE_EMBEDDINGS_CONTAINER
            )
            blob_client = container_client.get_blob_client(f"{doc_id}_images.json")
            content = json.dumps(descriptions).encode("utf-8")
            await blob_client.upload_blob(content, overwrite=True)
            return True
        except AzureError:
            return False

    async def load_image_descriptions(self, doc_id: str) -> Optional[dict]:
        """
        Load image descriptions for a document

        Args:
            doc_id: Document identifier

        Returns:
            Dictionary of image descriptions, or None if not found
        """
        try:
            container_client = self.blob_service_client.get_container_client(
                settings.AZURE_STORAGE_EMBEDDINGS_CONTAINER
            )
            blob_client = container_client.get_blob_client(f"{doc_id}_images.json")
            download = await blob_client.download_blob()
            content = await download.readall()
            return json.loads(content.decode("utf-8"))
        except AzureError:
            return None

    async def save_table_summaries(self, doc_id: str, summaries: dict) -> bool:
        """
        Save table summaries for a document

        Args:
            doc_id: Document identifier
            summaries: Dictionary mapping table keys to summaries

        Returns:
            True if successful, False otherwise
        """
        try:
            container_client = self.blob_service_client.get_container_client(
                settings.AZURE_STORAGE_EMBEDDINGS_CONTAINER
            )
            blob_client = container_client.get_blob_client(f"{doc_id}_tables.json")
            content = json.dumps(summaries).encode("utf-8")
            await blob_client.upload_blob(content, overwrite=True)
            return True
        except AzureError:
            return False

    async def load_table_summaries(self, doc_id: str) -> Optional[dict]:
        """
        Load table summaries for a document

        Args:
            doc_id: Document identifier

        Returns:
            Dictionary of table summaries, or None if not found
        """
        try:
            container_client = self.blob_service_client.get_container_client(
                settings.AZURE_STORAGE_EMBEDDINGS_CONTAINER
            )
            blob_client = container_client.get_blob_client(f"{doc_id}_tables.json")
            download = await blob_client.download_blob()
            content = await download.readall()
            return json.loads(content.decode("utf-8"))
        except AzureError:
            return None


# Create appropriate storage service based on configuration
# Use local storage if no Azure connection string is provided
if settings.AZURE_STORAGE_CONNECTION_STRING and len(settings.AZURE_STORAGE_CONNECTION_STRING) > 10:
    print("Initializing Azure Blob Storage Service")
    storage_service = BlobStorageService()
else:
    print("Initializing Local File Storage Service (development mode)")
    storage_service = LocalStorageService()
