"""
Text Cleaning and Preprocessing Pipeline
========================================
Specialized cleaning techniques for technical PDF documents:
1. Header & Footer Removal (strips recurring institutional headers and page numbers)
2. Whitespace & Hyphenation Normalization (fixes line breaks, merges hyphenated words)
3. HTML Entity & Character Decoding (converts &#8377; to ₹, &amp; to &, etc.)
4. Code-Block & Indentation Preservation (prevents collapsing indentation inside code)
"""

import re
import html
from typing import List, Dict, Any
from .loaders import LoadedPage


class TextCleaner:
    def __init__(
        self,
        strip_headers: bool = True,
        strip_footers: bool = True,
        normalize_whitespace: bool = True,
        decode_entities: bool = True,
        preserve_code_blocks: bool = True
    ):
        self.strip_headers = strip_headers
        self.strip_footers = strip_footers
        self.normalize_whitespace = normalize_whitespace
        self.decode_entities = decode_entities
        self.preserve_code_blocks = preserve_code_blocks
        
        # Regex patterns for recurrent document headers/footers
        self.header_patterns = [
            re.compile(r"^Web Designing Workshop \(BCS-353\)\s*", re.MULTILINE),
            re.compile(r"^Hi-Tech Institute of Engineering & Technology\s*", re.MULTILINE),
            re.compile(r"^Web Designing Workshop \(BCS-353\)\s+Hi-Tech Institute.*$", re.MULTILINE)
        ]
        self.footer_patterns = [
            re.compile(r"^Page\s+\d+\s*$", re.MULTILINE),
            re.compile(r"^\s*\d+\s*$", re.MULTILINE)  # Standalone page number
        ]

    def remove_headers_and_footers(self, text: str) -> str:
        """Removes running headers and footers that repeat across pages."""
        cleaned = text
        if self.strip_headers:
            for pattern in self.header_patterns:
                cleaned = pattern.sub("", cleaned)
        if self.strip_footers:
            for pattern in self.footer_patterns:
                cleaned = pattern.sub("", cleaned)
        return cleaned

    def fix_hyphenations(self, text: str) -> str:
        """Fixes words split across lines with hyphens (e.g., 'regis-\ntration' -> 'registration')."""
        return re.sub(r'(\b\w+)-\n(\w+\b)', r'\1\2', text)

    def decode_html_entities(self, text: str) -> str:
        """Decodes HTML entities like &#8377; (₹), &lt; (<), &gt; (>), &amp; (&)."""
        # Specific currency symbol
        text = text.replace("&#8377;", "₹")
        text = text.replace("&nbsp;", " ")
        return html.unescape(text)

    def clean(self, text: str) -> str:
        """Applies full cleaning pipeline with code block sensitivity."""
        if not text:
            return ""

        # Step 1: Decode entities
        if self.decode_entities:
            text = self.decode_html_entities(text)

        # Step 2: Remove repetitive headers and footers
        text = self.remove_headers_and_footers(text)

        # Step 3: Fix hyphenated line breaks
        text = self.fix_hyphenations(text)

        # Step 4: Normalize whitespaces while respecting code blocks
        if self.normalize_whitespace:
            if self.preserve_code_blocks and ("<html" in text.lower() or "function" in text or "var " in text or "{" in text):
                # Selective normalization: normalize non-code paragraphs, keep indentation
                lines = text.split("\n")
                cleaned_lines = []
                for line in lines:
                    # Strip trailing whitespace only, keep leading indentation
                    cleaned_lines.append(line.rstrip())
                # Collapse more than 2 consecutive blank lines
                text = "\n".join(cleaned_lines)
                text = re.sub(r'\n{3,}', '\n\n', text)
            else:
                # Standard paragraph normalization
                lines = [line.strip() for line in text.split("\n") if line.strip()]
                text = "\n".join(lines)
                text = re.sub(r'[ \t]+', ' ', text)
                text = re.sub(r'\n{3,}', '\n\n', text)

        return text.strip()


def clean_text(text: str) -> str:
    """Convenience functional interface for cleaning text."""
    cleaner = TextCleaner()
    return cleaner.clean(text)


def sanitize_document_pages(pages: List[LoadedPage]) -> List[LoadedPage]:
    """Sanitizes an entire list of LoadedPage objects, preserving page metadata."""
    cleaner = TextCleaner()
    sanitized = []
    for page in pages:
        cleaned_content = cleaner.clean(page.text)
        if cleaned_content:  # Discard empty pages after cleaning
            sanitized.append(LoadedPage(
                page_number=page.page_number,
                text=cleaned_content,
                metadata={**page.metadata, "cleaned": True}
            ))
    return sanitized

