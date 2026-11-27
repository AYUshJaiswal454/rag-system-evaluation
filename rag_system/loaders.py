"""
PDF Document Loaders Comparison and Implementations
===================================================
Provides wrappers for:
1. PyPDF (Pure Python, lightweight)
2. PyMuPDF / fitz (High speed C-based extraction)
3. pdfplumber (Visual layout and table extraction)
4. PyMuPDF4LLM (Markdown conversion for LLMs)
"""

import time
import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class LoadedPage:
    page_number: int
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def load_pdf_pypdf(file_path: str) -> List[LoadedPage]:
    """
    Load PDF using pypdf.
    Pure Python, minimal dependencies, fast for plain digital text.
    """
    import pypdf
    pages = []
    reader = pypdf.PdfReader(file_path)
    for idx, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append(LoadedPage(
            page_number=idx + 1,
            text=text,
            metadata={
                "source": os.path.basename(file_path),
                "loader": "pypdf",
                "page": idx + 1,
                "total_pages": len(reader.pages)
            }
        ))
    return pages


def load_pdf_pymupdf(file_path: str) -> List[LoadedPage]:
    """
    Load PDF using PyMuPDF (fitz).
    C++ powered, extremely fast, preserves block structure.
    """
    import pymupdf
    pages = []
    doc = pymupdf.open(file_path)
    for idx, page in enumerate(doc):
        text = page.get_text("text") or ""
        images = page.get_images()
        pages.append(LoadedPage(
            page_number=idx + 1,
            text=text,
            metadata={
                "source": os.path.basename(file_path),
                "loader": "pymupdf",
                "page": idx + 1,
                "total_pages": len(doc),
                "has_images": len(images) > 0,
                "image_count": len(images)
            }
        ))
    doc.close()
    return pages


def load_pdf_pdfplumber(file_path: str, max_pages: Optional[int] = None) -> List[LoadedPage]:
    """
    Load PDF using pdfplumber.
    Superior table detection and visual bounding-box layout parsing.
    """
    import pdfplumber
    pages = []
    with pdfplumber.open(file_path) as pdf:
        target_pages = pdf.pages[:max_pages] if max_pages else pdf.pages
        total_p = len(pdf.pages)
        for idx, page in enumerate(target_pages):
            text = page.extract_text() or ""
            # Also extract tables if present
            tables = page.extract_tables()
            table_count = len(tables) if tables else 0
            pages.append(LoadedPage(
                page_number=idx + 1,
                text=text,
                metadata={
                    "source": os.path.basename(file_path),
                    "loader": "pdfplumber",
                    "page": idx + 1,
                    "total_pages": total_p,
                    "table_count": table_count
                }
            ))
    return pages


def load_pdf_markdown(file_path: str) -> str:
    """
    Load PDF into structured Markdown using pymupdf4llm.
    Automatically formats headings (#, ##), tables (|), and code blocks.
    Ideal for modern LLM RAG chunking.
    """
    try:
        import pymupdf4llm
        md_text = pymupdf4llm.to_markdown(file_path)
        return md_text
    except Exception as e:
        return f"Markdown conversion failed: {e}"


class PDFLoaderComparison:
    """
    Benchmarks and compares all PDF loaders on a given PDF file.
    """
    @staticmethod
    def run_benchmark(file_path: str) -> Dict[str, Any]:
        results = {}
        
        # 1. PyPDF
        t0 = time.time()
        pypdf_pages = load_pdf_pypdf(file_path)
        t_pypdf = time.time() - t0
        chars_pypdf = sum(len(p.text) for p in pypdf_pages)
        results["pypdf"] = {
            "time_sec": round(t_pypdf, 4),
            "pages": len(pypdf_pages),
            "chars": chars_pypdf,
            "pros": "Pure Python, zero native binaries, fast setup, lightweight.",
            "cons": "Ignores complex multi-column layouts, collapses table columns, misses image text."
        }
        
        # 2. PyMuPDF
        t0 = time.time()
        pymupdf_pages = load_pdf_pymupdf(file_path)
        t_pymupdf = time.time() - t0
        chars_pymupdf = sum(len(p.text) for p in pymupdf_pages)
        results["pymupdf"] = {
            "time_sec": round(t_pymupdf, 4),
            "pages": len(pymupdf_pages),
            "chars": chars_pymupdf,
            "pros": "10-20x faster (C++ backend), detects layout blocks, handles images/fonts cleanly.",
            "cons": "Requires compiled binary wheels, tables extracted as raw text blocks."
        }
        
        # 3. pdfplumber (first 10 pages for benchmark speed)
        t0 = time.time()
        pdfplumber_pages = load_pdf_pdfplumber(file_path, max_pages=10)
        t_pdfplumber = time.time() - t0
        chars_pdfplumber = sum(len(p.text) for p in pdfplumber_pages)
        results["pdfplumber"] = {
            "time_sec": round(t_pdfplumber, 4),
            "pages_tested": len(pdfplumber_pages),
            "chars": chars_pdfplumber,
            "pros": "Exceptional table extraction, character-level coordinates, visual element debugging.",
            "cons": "Significantly slower on long documents, high memory usage."
        }
        
        # 4. pymupdf4llm (Markdown converter)
        t0 = time.time()
        md_text = load_pdf_markdown(file_path)
        t_md = time.time() - t0
        results["pymupdf4llm"] = {
            "time_sec": round(t_md, 4),
            "chars": len(md_text),
            "pros": "Outputs clean Markdown with headers (#, ##), tables, and bold/italic markup. Best for LLM chunkers.",
            "cons": "Heuristic formatting can occasionally misclassify code blocks or borders."
        }
        
        return results

