"""
Vision Service
Uses Azure OpenAI GPT-4o vision to describe pages and images from documents
Optimized for SOP documents with page-level rendering

Note: Vision capabilities require Azure OpenAI. Text-only tasks (like describe_table)
can use the configured LLM provider (Azure or Ollama).
"""
import asyncio
import base64
from typing import Optional, Dict, List
from io import BytesIO

from openai import AsyncAzureOpenAI
from core.config import settings
from services.llm_service import llm_service


class VisionService:
    """
    Service for generating image and page descriptions using Azure OpenAI vision models
    Optimized for SOP documents with page-level processing

    Vision tasks (describe_page, describe_image) always use Azure OpenAI.
    Text-only tasks (describe_table) use the configured LLM provider.
    """

    def __init__(self):
        self.client = AsyncAzureOpenAI(
            api_key=settings.AZURE_OPENAI_API_KEY,
            api_version=settings.AZURE_OPENAI_API_VERSION,
            azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
        )
        self.deployment = settings.AZURE_OPENAI_VISION_DEPLOYMENT
        self.llm = llm_service

    async def describe_page(
        self,
        page_image_data: bytes,
        page_number: int,
        context: str = "",
        detail: str = "low"
    ) -> Dict[str, str]:
        """
        Generate a description of a rendered page using vision model

        This is better for SOP documents than extracting individual images,
        as it captures the complete layout including vector graphics

        Args:
            page_image_data: Raw page image bytes
            page_number: Page number
            context: Optional context about the document
            detail: Level of detail ("low", "high", or "auto") - use "low" for speed

        Returns:
            Dictionary with description and extracted content
        """
        # Encode image to base64
        base64_image = base64.b64encode(page_image_data).decode('utf-8')

        # Build the prompt optimized for SOP pages
        system_prompt = """You are an expert at analyzing SOP (Standard Operating Procedure) documents.

For this page, provide:
1. A concise description of what the page contains
2. The main topic or section title
3. Any diagrams, flowcharts, or tables visible
4. Key information that would be important for search and retrieval

Keep your response concise and focused on searchable content."""

        user_prompt = f"""Analyze page {page_number}{f' of {context}' if context else ''}.

Provide a description that would help someone find this page when searching for information.

Format:
TITLE: [main section title]
DESCRIPTION: [what this page covers]
VISUAL_ELEMENTS: [diagrams, tables, flowcharts mentioned]
KEY_CONTENT: [important topics, procedures, or information]"""

        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self._describe_sync,
            base64_image,
            system_prompt,
            user_prompt,
            detail
        )

    async def describe_image(
        self,
        image_data: bytes,
        context: str = "",
        detail: str = "high"
    ) -> Dict[str, str]:
        """
        Generate a description of an individual image using vision model

        Args:
            image_data: Raw image bytes
            context: Optional context about the document/image
            detail: Level of detail ("low", "high", or "auto")

        Returns:
            Dictionary with description and extracted text
        """
        # Encode image to base64
        base64_image = base64.b64encode(image_data).decode('utf-8')

        # Build the prompt with context
        system_prompt = """You are an expert at analyzing images from documents, particularly SOP (Standard Operating Procedure) documents.

Analyze the image and provide:
1. A clear, concise description of what the image shows
2. Any text visible in the image
3. The type of image (diagram, table, screenshot, flowchart, etc.)
4. Key information that would be important for retrieval

Format your response as:
DESCRIPTION: [your description]
TYPE: [image type]
TEXT: [any text content]
KEY_POINTS: [important information for search]"""

        user_prompt = f"Analyze this image{f' from this context: {context}' if context else ''}."

        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self._describe_sync,
            base64_image,
            system_prompt,
            user_prompt,
            detail
        )

    def _describe_sync(
        self,
        base64_image: str,
        system_prompt: str,
        user_prompt: str,
        detail: str
    ) -> Dict[str, str]:
        """
        Synchronous image description implementation
        """
        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{base64_image}",
                                "detail": detail
                            }
                        }
                    ]
                }
            ],
            max_tokens=1000,
        )

        content = response.choices[0].message.content or ""

        # Parse structured response
        result = {
            "description": "",
            "type": "unknown",
            "text": "",
            "key_points": "",
            "title": "",
            "visual_elements": "",
            "key_content": ""
        }

        for line in content.split('\n'):
            line = line.strip()
            if line.startswith("DESCRIPTION:"):
                result["description"] = line[12:].strip()
            elif line.startswith("TYPE:"):
                result["type"] = line[5:].strip()
            elif line.startswith("TEXT:"):
                result["text"] = line[5:].strip()
            elif line.startswith("KEY_POINTS:"):
                result["key_points"] = line[11:].strip()
            elif line.startswith("TITLE:"):
                result["title"] = line[6:].strip()
            elif line.startswith("VISUAL_ELEMENTS:"):
                result["visual_elements"] = line[16:].strip()
            elif line.startswith("KEY_CONTENT:"):
                result["key_content"] = line[12:].strip()

        # If parsing failed, use the full content as description
        if not result["description"]:
            result["description"] = content

        return result

    async def describe_table(
        self,
        table_text: str,
        context: str = ""
    ) -> str:
        """
        Generate a natural language summary of a table

        Uses the configured LLM provider (Azure or Ollama).

        Args:
            table_text: Raw table text
            context: Optional context about the document

        Returns:
            Natural language summary of the table
        """
        prompt = f"""Analyze this table{f' from this context: {context}' if context else ''} and provide:

1. A clear summary of what the table shows
2. The key columns and their meanings
3. Important patterns, thresholds, or decision points
4. Any critical information for SOP compliance

Table data:
{table_text}

Provide a concise summary that would help someone find this table via search."""

        response = await self.llm.chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert at analyzing tables in SOP documents. Provide clear, searchable summaries."
                },
                {"role": "user", "content": prompt}
            ],
            max_tokens=500,
        )

        return response or table_text

    def image_to_base64(self, image_data: bytes) -> str:
        """Convert image bytes to base64 string"""
        return base64.b64encode(image_data).decode('utf-8')


# Singleton instance
vision_service = VisionService()
