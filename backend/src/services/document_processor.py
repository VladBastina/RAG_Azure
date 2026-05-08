"""
Document Processing Service
Handles document parsing, chunking, and preparation for embedding
Optimized for SOP documents with semantic chunking, image, and table extraction
"""
import os
from typing import List, Dict, Optional, Any, Tuple
import re
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from docx import Document as DocxDocument
import fitz  # PyMuPDF

from core.config import settings


class TextChunk:
    """Represents a chunk of text from a document with multimodal metadata"""

    def __init__(self, text: str, index: int, metadata: dict = None):
        self.text = text
        self.index = index
        self.metadata = metadata or {}

    def to_dict(self) -> dict:
        return {"text": self.text, "index": self.index, "metadata": self.metadata}


class DocumentProcessor:
    """
    Service for processing documents into chunks for RAG
    Optimized for SOP documents with semantic chunking
    """

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
    ):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

    def parse_pdf(self, content: bytes, filename: str) -> Dict[str, Any]:
        """
        Extract text and metadata from PDF
        Uses markdown conversion for better structure preservation
        Also extracts images and tables with page numbers

        Args:
            content: PDF file content as bytes
            filename: Name of the file

        Returns:
            Dictionary with text, images, tables, and metadata
        """
        result = {
            "text": "",
            "images": [],
            "tables": [],
            "page_count": 0,
            "extraction_method": ""
        }

        # Extract text using pymupdf4llm (requires saving to temp file)
        try:
            import pymupdf4llm
            import tempfile

            # Save to temp file for pymupdf4llm
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(content)
                tmp_path = tmp.name

            try:
                # Use embedded text only (disable OCR to avoid Tesseract dependency)
                # Enable page separators for proper page mapping
                md_text = pymupdf4llm.to_markdown(tmp_path, use_ocr=False, page_separators=True)
                if md_text and len(md_text) > 1000:
                    # Clean up the markdown text
                    md_text = self._clean_markdown_text(md_text)
                    result["text"] = md_text
                    result["extraction_method"] = "markdown"
            finally:
                # Clean up temp file
                try:
                    os.unlink(tmp_path)
                except:
                    pass
        except Exception as e:
            print(f"Warning: Could not use markdown conversion: {e}")

        # Fallback to pypdf if markdown didn't work
        if not result.get("text") or len(result["text"]) < 1000:
            pdf_file = BytesIO(content)
            reader = PdfReader(pdf_file)
            text = ""
            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text()
                text += f"\n--- Page {page_num + 1} ---\n" + page_text + "\n"
            result["text"] = text
            result["extraction_method"] = "pypdf"

        # Get page count
        try:
            pdf_file = BytesIO(content)
            reader = PdfReader(pdf_file)
            result["page_count"] = len(reader.pages)
        except:
            pass

        # Extract images with page numbers if enabled
        if settings.MULTIMODAL_ENABLED and settings.EXTRACT_IMAGES:
            result["images"] = self._extract_images_with_page_numbers(content)

        # Extract tables with page numbers if enabled
        if settings.MULTIMODAL_ENABLED and settings.EXTRACT_TABLES:
            result["tables"] = self._extract_tables_with_page_numbers(content)

        return result

    def _extract_images_with_page_numbers(self, content: bytes) -> List[Dict[str, Any]]:
        """
        Extract images from PDF with page numbers
        Filters out black/empty images

        Args:
            content: PDF file content as bytes

        Returns:
            List of image dictionaries with page numbers
        """
        images = []
        try:
            doc = fitz.open(stream=content, filetype="pdf")

            for page_num in range(len(doc)):
                page = doc[page_num]
                image_list = page.get_images(full=True)

                for img_index, img in enumerate(image_list):
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]

                    # Check if image is useful
                    is_useful, reason = self._check_image_useful(image_bytes)

                    if is_useful:
                        images.append({
                            "page": page_num + 1,
                            "index": img_index,
                            "ext": image_ext,
                            "bytes": image_bytes,
                            "reason": reason
                        })

            doc.close()
        except Exception as e:
            print(f"Warning: Could not extract images: {e}")

        return images

    def _check_image_useful(self, image_bytes: bytes) -> Tuple[bool, str]:
        """
        Check if an image is useful (not black/empty)

        Args:
            image_bytes: Image data as bytes

        Returns:
            Tuple of (is_useful, reason)
        """
        # Quick check: file size
        if len(image_bytes) < 300:
            return False, f"Too small ({len(image_bytes)} bytes)"

        try:
            from PIL import Image
            import numpy as np

            img = Image.open(BytesIO(image_bytes))
            width, height = img.size
            img_array = np.array(img.convert('RGB'))
            avg_brightness = np.mean(img_array)

            if avg_brightness < 30:
                return False, f"Mostly black (brightness: {avg_brightness:.1f})"

            if avg_brightness > 240:
                return False, f"Mostly white (brightness: {avg_brightness:.1f})"

            if np.std(img_array) < 10:
                return False, f"Low variance (std: {np.std(img_array):.1f})"

            return True, f"Useful ({width}x{height}, brightness: {avg_brightness:.1f})"

        except Exception as e:
            return False, f"Error checking: {e}"

    def _clean_markdown_text(self, md_text: str) -> str:
        """
        Clean up markdown text from pymupdf4llm
        - Removes image placeholders
        - Removes picture text blocks
        - Converts figure headers to plain text (not headers)
        """
        lines = md_text.split('\n')
        cleaned = []
        skip_next = False

        for i, line in enumerate(lines):
            stripped = line.strip()

            # Skip image placeholders
            if 'picture' in stripped.lower() and 'intentionally omitted' in stripped.lower():
                continue

            # Skip picture text blocks
            if 'Start of picture text' in stripped or 'End of picture text' in stripped:
                continue

            # Skip lines with just <br> tags from picture text
            if stripped == '**----- Start of picture text -----**<br>' or stripped == '**----- End of picture text -----**<br>':
                continue

            # Convert figure headers to plain text (remove ## prefix)
            # This prevents figures from being treated as section boundaries
            if re.match(r'^#+\s*\*?\*?Figure\s+\d+[:\s]', line, re.IGNORECASE):
                # Remove the ## prefix but keep the text
                figure_text = re.sub(r'^#+\s*', '', line).strip()
                # Add as a comment/reference rather than a header
                cleaned.append(f"\n[Figure: {figure_text.replace('*', '').strip()}]\n")
                continue

            # Keep the line as-is
            cleaned.append(line)

        return '\n'.join(cleaned)

    def _extract_tables_with_page_numbers(self, content: bytes) -> List[Dict[str, Any]]:
        """
        Extract tables using pdfplumber with page numbers
        Filters out false positives (text that looks like tables but isn't)

        Args:
            content: PDF file content as bytes

        Returns:
            List of table dictionaries with page numbers
        """
        tables = []
        try:
            import pdfplumber
        except ImportError:
            return tables

        try:
            pdf_file = BytesIO(content)
            with pdfplumber.open(pdf_file) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_tables = page.extract_tables()
                    if page_tables:
                        for table_idx, table in enumerate(page_tables):
                            # Skip tables that are likely false positives
                            if not self._is_valid_table(table):
                                continue

                            table_md = self._table_to_markdown(table)

                            tables.append({
                                "page": page_num + 1,
                                "index": table_idx,
                                "rows": len(table),
                                "cols": len(table[0]) if table else 0,
                                "markdown": table_md
                            })
        except Exception as e:
            print(f"Warning: Could not extract tables: {e}")

        return tables

    def _is_valid_table(self, table: list) -> bool:
        """
        Check if a table is actually a table or just text in tabular format
        Rules:
        - Must have at least 2 rows and 2 columns
        - At least 50% of cells must have non-empty content
        - Must have consistent column counts across rows
        """
        if not table or len(table) < 2:
            return False

        # Check column count consistency
        col_counts = [len(row) for row in table]
        if len(set(col_counts)) > 2:  # Too much variation
            return False

        # Check for minimum columns
        max_cols = max(col_counts)
        if max_cols < 2:
            return False

        # Check for empty cells (should have at least 50% non-empty)
        total_cells = sum(len(row) for row in table)
        non_empty_cells = sum(
            1 for row in table
            for cell in row
            if cell and str(cell).strip() and len(str(cell).strip()) > 1
        )

        if total_cells == 0 or non_empty_cells / total_cells < 0.5:
            return False

        # Check for suspicious patterns (single column with wrapped text)
        if max_cols == 1:
            # Single column tables are often not real tables
            return False

        # Check if it's likely a figure caption or similar
        first_cell = str(table[0][0]) if table[0] else ""
        if "Figure" in first_cell or "Table" in first_cell:
            return False

        return True

    def _table_to_markdown(self, table: list) -> str:
        """Convert a table (list of lists) to markdown format"""
        if not table or not table[0]:
            return ""

        max_cols = max(len(row) for row in table)

        normalized = []
        for row in table:
            normalized_row = [str(cell) if cell is not None else "" for cell in row]
            while len(normalized_row) < max_cols:
                normalized_row.append("")
            normalized.append(normalized_row)

        md_lines = []
        header = "| " + " | ".join(normalized[0]) + " |"
        md_lines.append(header)

        separator = "| " + " | ".join(["---"] * max_cols) + " |"
        md_lines.append(separator)

        for row in normalized[1:]:
            row_md = "| " + " | ".join(row) + " |"
            md_lines.append(row_md)

        return "\n".join(md_lines)

    def parse_docx(self, content: bytes, filename: str) -> Dict[str, Any]:
        """
        Extract text from DOCX

        Args:
            content: DOCX file content as bytes
            filename: Name of the file

        Returns:
            Dictionary with text and metadata
        """
        docx_file = BytesIO(content)
        doc = DocxDocument(docx_file)
        text = "\n".join([paragraph.text for paragraph in doc.paragraphs])

        return {
            "text": text,
            "images": [],
            "tables": [],
            "page_count": 0,
            "extraction_method": "docx"
        }

    def parse_txt(self, content: bytes, filename: str) -> Dict[str, Any]:
        """
        Extract text from plain text file

        Args:
            content: TXT file content as bytes
            filename: Name of the file

        Returns:
            Dictionary with text and metadata
        """
        return {
            "text": content.decode("utf-8"),
            "images": [],
            "tables": [],
            "page_count": 0,
            "extraction_method": "txt"
        }

    def parse_document(self, content: bytes, filename: str) -> Dict[str, Any]:
        """
        Parse document based on file extension

        Args:
            content: File content as bytes
            filename: Name of the file

        Returns:
            Dictionary with text, images, tables, and metadata
        """
        extension = filename.split(".")[-1].lower()

        parsers = {
            "pdf": self.parse_pdf,
            "docx": self.parse_docx,
            "txt": self.parse_txt,
        }

        parser = parsers.get(extension)
        if not parser:
            raise ValueError(f"Unsupported file type: {extension}")

        return parser(content, filename)

    def detect_section_headers(self, md_text: str) -> List[Tuple[int, str, int, str]]:
        """
        Detect all section headers with their positions and levels.

        Returns list of: (position, title, level, full_line)

        Note: Filters out figures, TOC entries, and other non-section headers.
        """
        headers = []
        lines = md_text.split('\n')

        pos = 0

        # Patterns to skip
        figure_pattern = re.compile(r'^#+\s*\*?\*?Figure\s+\d+[:\s]', re.IGNORECASE)
        figure_ref_pattern = re.compile(r'^\[Figure:\s+', re.IGNORECASE)  # New format after cleaning
        toc_pattern = re.compile(r'^#+\s*\*?\*?Table of Contents\*?\*?', re.IGNORECASE)
        acronym_pattern = re.compile(r'^#+\s*ACRONYMS\s*$', re.IGNORECASE)

        # Patterns for section headers
        for line in lines:
            stripped = line.strip()

            # Skip empty lines, page markers, and image placeholders
            if not stripped:
                pos += len(line) + 1
                continue

            # Skip page markers
            if re.match(r'^---\s*end of page\.page_number=', stripped):
                pos += len(line) + 1
                continue
            if re.match(r'^---\s*Page\s+\d+\s*---', stripped):
                pos += len(line) + 1
                continue

            # Skip old-style page markers
            if re.match(r'^.*\|\s*\d+\s*$', stripped):
                pos += len(line) + 1
                continue

            # Skip image placeholders
            if 'picture' in stripped.lower() and 'intentionally omitted' in stripped.lower():
                pos += len(line) + 1
                continue

            # Skip figure references (new format after cleaning)
            if figure_ref_pattern.match(stripped):
                pos += len(line) + 1
                continue

            # Try markdown header
            md_match = re.match(r'^(#{1,6})\s+(.+)$', stripped)
            if md_match:
                md_level = len(md_match.group(1))
                title = md_match.group(2).strip()

                # Filter out figures, TOC, etc.
                if figure_pattern.match(stripped):
                    pos += len(line) + 1
                    continue
                if toc_pattern.match(stripped):
                    pos += len(line) + 1
                    continue
                if acronym_pattern.match(stripped):
                    pos += len(line) + 1
                    continue

                # Clean title - remove markdown bold markers
                title_clean = title.replace('*', '').replace('**', '').strip()

                # Try to extract level from numbered section (e.g., "1.2.3 Title")
                num_match = re.match(r'^(\d+(?:\.\d+)*)\s+', title_clean)
                if num_match:
                    # Calculate level from number of dots + 1
                    num = num_match.group(1)
                    level = num.count('.') + 1
                else:
                    # Use markdown level as fallback
                    level = md_level

                headers.append((pos, title_clean, level, line))
                pos += len(line) + 1
                continue

            # Try numbered section (1.1, 3.4.2, etc.)
            # Pattern: N.N.N... TITLE (TITLE starts with uppercase, min 4 chars)
            num_match = re.match(r'^(\d+(?:\.\d+)*)\s+([A-Z][A-Za-z0-9\s\-\/\(\):,&\']{4,})$', stripped)
            if num_match:
                num = num_match.group(1)
                title = num_match.group(2).strip()

                # Calculate level from number of dots
                level = num.count('.') + 1

                # Add header
                headers.append((pos, f"{num} {title}", level, line))

            pos += len(line) + 1

        return headers

    def extract_page_numbers_from_text(self, md_text: str) -> Dict[int, int]:
        """
        Find page markers in the text and map character positions to page numbers
        Supports both pymupdf4llm format "--- end of page.page_number=X ---"
        and fallback format "| N"
        """
        page_map = {}
        lines = md_text.split('\n')

        current_pos = 0
        current_page = 1

        # Patterns for page markers
        # pymupdf4llm format: "--- end of page.page_number=X ---"
        pymupdf_pattern = re.compile(r'^---\s*end of page\.page_number=(\d+)\s*---')
        # Fallback format for pypdf: "| N"
        fallback_pattern = re.compile(r'^.*\|\s*(\d+)\s*$')

        for line in lines:
            # Try pymupdf4llm format first
            match = pymupdf_pattern.match(line.strip())
            if match:
                current_page = int(match.group(1))
            else:
                # Try fallback format
                match = fallback_pattern.match(line.strip())
                if match:
                    current_page = int(match.group(1))

            # Map this position to current page
            page_map[current_pos] = current_page
            current_pos += len(line) + 1  # +1 for newline

        return page_map

    def create_semantic_chunks(
        self,
        md_text: str,
        headers: List[Tuple[int, str, int, str]],
        images: List[Dict],
        tables: List[Dict],
        doc_id: str,
        metadata: dict = None
    ) -> List[TextChunk]:
        """
        Create semantic chunks from detected headers.
        Each section becomes its own chunk.
        Images and tables are associated based on page number.

        Args:
            md_text: Full document text
            headers: Detected section headers
            images: Extracted images with page numbers
            tables: Extracted tables with page numbers
            doc_id: Document identifier
            metadata: Optional metadata

        Returns:
            List of TextChunk objects
        """
        chunks = []
        chunk_id = 0

        # Group images and tables by page number for fast lookup
        images_by_page = {}
        for img in images:
            page = img['page']
            if page not in images_by_page:
                images_by_page[page] = []
            images_by_page[page].append(img)

        tables_by_page = {}
        for tbl in tables:
            page = tbl['page']
            if page not in tables_by_page:
                tables_by_page[page] = []
            tables_by_page[page].append(tbl)

        # Find page markers to estimate page numbers for text positions
        page_map = self.extract_page_numbers_from_text(md_text)

        def get_page_for_pos(pos: int) -> int:
            """Get page number for a text position"""
            # Find closest page marker
            closest_pos = max([p for p in page_map.keys() if p <= pos], default=0)
            return page_map.get(closest_pos, 1)

        # Create chunks from headers
        for i, (pos, title, level, full_line) in enumerate(headers):
            # Find end position (next header or end of text)
            if i + 1 < len(headers):
                end_pos = headers[i + 1][0]
            else:
                end_pos = len(md_text)

            # Extract content
            content = md_text[pos:end_pos].strip()

            # Skip if content is too short (likely a false positive)
            if len(content) < 50:
                continue

            # Estimate page range for this section
            start_page = get_page_for_pos(pos)
            end_page = get_page_for_pos(end_pos - 1) if end_pos > pos else start_page

            # Find images and tables in this page range
            section_images = []
            for page in range(start_page, end_page + 1):
                if page in images_by_page:
                    section_images.extend(images_by_page[page])

            section_tables = []
            for page in range(start_page, end_page + 1):
                if page in tables_by_page:
                    section_tables.extend(tables_by_page[page])

            # Create chunk metadata
            chunk_metadata = {
                **(metadata or {}),
                "doc_id": doc_id,
                "chunk_index": chunk_id,
                "position": pos,
                "section": title,
                "section_level": level,
                "page_range": f"{start_page}-{end_page}",
                "chunk_type": "semantic_section"
            }

            # Add image info to metadata
            if section_images:
                chunk_metadata["image_count"] = len(section_images)
                chunk_metadata["images"] = [
                    {"page": img["page"], "index": img["index"], "ext": img["ext"]}
                    for img in section_images
                ]

            # Add table info to metadata
            if section_tables:
                chunk_metadata["table_count"] = len(section_tables)
                chunk_metadata["tables"] = [
                    {"page": tbl["page"], "rows": tbl["rows"], "cols": tbl["cols"]}
                    for tbl in section_tables
                ]

            chunks.append(TextChunk(content, chunk_id, chunk_metadata))
            chunk_id += 1

        return chunks

    def chunk_by_semantic_structure(
        self,
        parsed_doc: Dict[str, Any],
        doc_id: str,
        metadata: dict = None
    ) -> List[TextChunk]:
        """
        Chunk document by semantic structure (sections)
        One chunk per section with associated images and tables

        Args:
            parsed_doc: Parsed document dictionary
            doc_id: Document identifier
            metadata: Optional metadata

        Returns:
            List of TextChunk objects
        """
        text = parsed_doc["text"]
        images = parsed_doc.get("images", [])
        tables = parsed_doc.get("tables", [])

        # Detect section headers
        headers = self.detect_section_headers(text)

        if not headers:
            # Fallback to regular chunking if no headers found
            return self._fallback_chunking(text, doc_id, metadata)

        # Create semantic chunks
        chunks = self.create_semantic_chunks(
            text, headers, images, tables, doc_id, metadata
        )

        return chunks

    def chunk_by_structure(
        self,
        parsed_doc: Dict[str, Any],
        doc_id: str,
        metadata: dict = None
    ) -> List[TextChunk]:
        """
        Chunk document by structure (semantic sections)

        This method now uses semantic chunking which:
        - Creates one chunk per section
        - Associates images and tables by page number
        - Preserves section hierarchy

        Args:
            parsed_doc: Parsed document dictionary
            doc_id: Document identifier
            metadata: Optional metadata

        Returns:
            List of TextChunk objects
        """
        return self.chunk_by_semantic_structure(parsed_doc, doc_id, metadata)

    def _fallback_chunking(
        self,
        text: str,
        doc_id: str,
        metadata: dict = None
    ) -> List[TextChunk]:
        """
        Fixed-size chunking as fallback

        Args:
            text: Input text to chunk
            doc_id: Document identifier
            metadata: Optional metadata

        Returns:
            List of TextChunk objects
        """
        text = re.sub(r"\s+", " ", text).strip()
        chunks = []
        start = 0
        chunk_index = 0

        while start < len(text):
            end = start + self.chunk_size

            # Try to break at a sentence boundary
            if end < len(text):
                boundary = text[end : end + 100]
                for delim in [". ", "! ", "? ", "\n"]:
                    if delim in boundary:
                        end += boundary.index(delim) + len(delim)
                        break

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunk_metadata = {
                    **(metadata or {}),
                    "doc_id": doc_id,
                    "chunk_index": chunk_index,
                    "position": start,
                    "chunk_type": "fallback"
                }
                chunks.append(TextChunk(chunk_text, chunk_index, chunk_metadata))
                chunk_index += 1

            start = end - self.chunk_overlap

        return chunks

    def process_document(
        self,
        content: bytes,
        filename: str,
        doc_id: str,
        metadata: dict = None,
        image_descriptions: Dict[str, Any] = None,
        table_summaries: Dict[str, Any] = None
    ) -> List[TextChunk]:
        """
        Full pipeline: parse and chunk a document

        Args:
            content: File content as bytes
            filename: Name of the file
            doc_id: Document identifier
            metadata: Optional metadata
            image_descriptions: Optional pre-computed image descriptions
            table_summaries: Optional pre-computed table summaries

        Returns:
            List of TextChunk objects
        """
        parsed = self.parse_document(content, filename)
        doc_metadata = {
            "filename": filename,
            "page_count": parsed.get("page_count", 0),
            "extraction_method": parsed.get("extraction_method", ""),
            "image_count": len(parsed.get("images", [])),
            "table_count": len(parsed.get("tables", [])),
            **(metadata or {})
        }

        # Choose chunking strategy
        if settings.CHUNK_BY_STRUCTURE:
            chunks = self.chunk_by_semantic_structure(parsed, doc_id, doc_metadata)
        else:
            chunks = self._fallback_chunking(parsed["text"], doc_id, doc_metadata)

        return chunks

    def save_images_to_disk(
        self,
        images: List[Dict],
        output_dir: Path,
        doc_id: str
    ) -> List[str]:
        """
        Save extracted images to disk

        Args:
            images: List of image dictionaries with bytes
            output_dir: Directory to save images
            doc_id: Document identifier for subdirectory

        Returns:
            List of saved image paths
        """
        saved_paths = []

        if not images:
            return saved_paths

        # Create subdirectory for this document
        doc_image_dir = output_dir / doc_id
        doc_image_dir.mkdir(parents=True, exist_ok=True)

        for img in images:
            filename = f"page_{img['page']}_img_{img['index']}.{img['ext']}"
            filepath = doc_image_dir / filename

            try:
                with open(filepath, "wb") as f:
                    f.write(img["bytes"])
                saved_paths.append(str(filepath))
            except Exception as e:
                print(f"Warning: Could not save image {filename}: {e}")

        return saved_paths


# Singleton instance
document_processor = DocumentProcessor()
