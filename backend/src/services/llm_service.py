"""
LLM Service - Supports Azure OpenAI and Ollama for local development

Providers:
  - azure: Azure OpenAI (GPT-4) - Production
  - ollama: Local Ollama models (e.g., gemma4:e4b) - Development
"""
from openai import AsyncAzureOpenAI
from typing import List, Dict, Optional

from core.config import settings


class OllamaLLMService:
    """Local LLM service using Ollama"""

    def __init__(self):
        self.model = settings.OLLAMA_MODEL
        self._client: Optional["ollama.AsyncClient"] = None

    @property
    def client(self) -> "ollama.AsyncClient":
        """Lazy init the Ollama client"""
        if self._client is None:
            import ollama
            self._client = ollama.AsyncClient(
                host=settings.OLLAMA_BASE_URL
            )
        return self._client

    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1000,
    ) -> str:
        """
        Generate a chat completion using Ollama

        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            Generated response text
        """
        response = await self.client.chat(
            model=self.model,
            messages=messages,
            options={
                "temperature": temperature,
                "num_predict": max_tokens,
            }
        )

        return response.get("message", {}).get("content", "")

    async def close(self):
        """Close the Ollama client"""
        if self._client:
            await self._client.close()
            self._client = None


class AzureLLMService:
    """Azure OpenAI LLM service"""

    def __init__(self):
        self.client = AsyncAzureOpenAI(
            api_key=settings.AZURE_OPENAI_API_KEY,
            api_version=settings.AZURE_OPENAI_API_VERSION,
            azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
        )
        self.model = settings.AZURE_OPENAI_CHAT_DEPLOYMENT

    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1000,
    ) -> str:
        """
        Generate a chat completion using Azure OpenAI

        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            Generated response text
        """
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        return response.choices[0].message.content


class LLMService:
    """Unified LLM service that delegates to the appropriate provider"""

    def __init__(self):
        self.provider = settings.LLM_PROVIDER.lower()

        if self.provider == "ollama":
            print(f"Initializing Ollama LLM Service (model: {settings.OLLAMA_MODEL})")
            self._service = OllamaLLMService()
        elif self.provider == "azure":
            print(f"Initializing Azure OpenAI LLM Service (model: {settings.AZURE_OPENAI_CHAT_DEPLOYMENT})")
            self._service = AzureLLMService()
        else:
            raise ValueError(
                f"Invalid LLM_PROVIDER: {self.provider}. "
                "Must be 'azure' or 'ollama'."
            )

    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1000,
    ) -> str:
        """Generate a chat completion"""
        return await self._service.chat_completion(messages, temperature, max_tokens)

    @property
    def is_local(self) -> bool:
        """Check if the current provider is local (Ollama)"""
        return self.provider == "ollama"

    async def close(self):
        """Close any open connections"""
        if hasattr(self._service, 'close'):
            await self._service.close()


# Singleton instance
llm_service = LLMService()
