"""
End-to-End RAG Pipeline Orchestrator
====================================
Integrates:
- Load: PyMuPDF / PyPDF
- Clean: TextCleaner (header/footer stripping & code block preservation)
- Chunk: DocumentStructureChunker (The Best Method)
- Embed: LocalSTEmbedding (Sentence-Transformers all-MiniLM-L6-v2)
- Vector DB: ChromaDB and FAISS
- Retrieve & Synthesize: Cosine similarity retrieval with citations
"""

import os
import numpy as np
from typing import List, Dict, Any, Optional

from .loaders import load_pdf_pymupdf, LoadedPage
from .cleaners import sanitize_document_pages
from .chunkers import DocumentStructureChunker, TextChunk
from .embeddings import get_embedding_model, BaseEmbeddingModel
from .vector_dbs import ChromaVectorDB, FAISSVectorDB
from .ocr_data import LAB_CODE_MODULES


class RAGPipeline:
    def __init__(
        self,
        pdf_path: str = "web_designing_lab_manual.pdf",
        embedding_type: str = "local",
        chroma_dir: str = "./chroma_db",
        faiss_dir: str = "./faiss_store"
    ):
        self.pdf_path = pdf_path
        self.embedding_type = embedding_type
        self.chroma_dir = chroma_dir
        self.faiss_dir = faiss_dir
        
        self.embedder: BaseEmbeddingModel = get_embedding_model(embedding_type)
        self.chroma_db: Optional[ChromaVectorDB] = None
        self.faiss_db: Optional[FAISSVectorDB] = None
        self.indexed_chunks: List[TextChunk] = []
        self.is_indexed: bool = False

    def build_index(self, include_ocr_code: bool = True):
        """Executes the full Load -> Clean -> Chunk -> Embed -> Store pipeline."""
        print(f"\n[1/5] Loading PDF: {self.pdf_path} via PyMuPDF...")
        raw_pages = load_pdf_pymupdf(self.pdf_path)
        print(f"      Loaded {len(raw_pages)} pages.")

        print("[2/5] Cleaning and normalizing text...")
        cleaned_pages = sanitize_document_pages(raw_pages)
        print(f"      Cleaned {len(cleaned_pages)} pages (stripped recurring headers/footers).")

        print("[3/5] Chunking document using Document-Structure Chunker (Best Method)...")
        chunker = DocumentStructureChunker()
        chunks = chunker.chunk_document(cleaned_pages)
        print(f"      Extracted {len(chunks)} structural experiment units.")

        # Ingest OCR code blocks if requested
        if include_ocr_code and LAB_CODE_MODULES:
            print(f"      Ingesting {len(LAB_CODE_MODULES)} code modules from lab manual...")
            for mod in LAB_CODE_MODULES:
                exp_no = mod["experiment_no"]
                fname = mod["filename"]
                code_text = f"### EXPERIMENT NO. {exp_no} - Code File: {fname}\n```{mod['language']}\n{mod['code']}\n```"
                chunks.append(TextChunk(
                    chunk_id=f"ocr_exp{exp_no}_{fname.replace('.', '_').replace(' ', '_')}",
                    text=code_text,
                    method="document_structure",
                    metadata={
                        "experiment_no": exp_no,
                        "filename": fname,
                        "language": mod["language"],
                        "section_type": "source_code",
                        "is_code": True,
                        "source": "lab_manual_code"
                    }
                ))

        self.indexed_chunks = chunks
        print(f"      Total chunks ready for indexing: {len(chunks)}")

        print(f"[4/5] Generating dense embeddings using {self.embedder.__class__.__name__}...")
        texts = [c.text for c in chunks]
        embeddings = self.embedder.encode(texts)
        print(f"      Generated embedding matrix shape: {embeddings.shape}")

        print("[5/5] Indexing vectors into ChromaDB and FAISS...")
        # Index into ChromaDB
        self.chroma_db = ChromaVectorDB(
            collection_name="web_designing_lab",
            persist_dir=self.chroma_dir
        )
        self.chroma_db.add_chunks(chunks, embeddings)

        # Index into FAISS
        self.faiss_db = FAISSVectorDB(
            dimension=embeddings.shape[1],
            index_file=os.path.join(self.faiss_dir, "faiss_index.bin") if self.faiss_dir else None
        )
        self.faiss_db.add_chunks(chunks, embeddings)

        self.is_indexed = True
        print(">>> RAG Pipeline Indexing Complete! Ready for queries.\n")

    def query(
        self,
        question: str,
        top_k: int = 3,
        filter_metadata: Optional[Dict[str, Any]] = None,
        db_engine: str = "chroma"
    ) -> Dict[str, Any]:
        """
        Retrieves context chunks and generates a grounded response.
        """
        if not self.is_indexed:
            raise RuntimeError("Pipeline must be indexed before querying. Call .build_index() first.")

        # 1. Embed query
        query_emb = self.embedder.encode(question)

        # 2. Retrieve top-k chunks
        if db_engine == "chroma":
            matches = self.chroma_db.search(query_emb, top_k=top_k, filter_metadata=filter_metadata)
        else:
            matches = self.faiss_db.search(query_emb, top_k=top_k, filter_metadata=filter_metadata)

        # 3. Format context
        context_blocks = []
        for i, match in enumerate(matches, 1):
            exp_info = f" [Exp {match['metadata'].get('experiment_no', 'N/A')}]" if 'experiment_no' in match['metadata'] else ""
            file_info = f" [File: {match['metadata'].get('filename')}]" if 'filename' in match['metadata'] else ""
            header = f"[Source {i}{exp_info}{file_info} | Sim: {match.get('similarity', 0):.4f}]"
            context_blocks.append(f"{header}\n{match['text']}")

        full_context = "\n\n---\n\n".join(context_blocks)

        # 4. Generate structured synthesis prompt
        prompt = f"""You are an expert technical teaching assistant for Web Designing Workshop (BCS-353).
Answer the user's question accurately using ONLY the context provided below from the lab manual.

### CONTEXT:
{full_context}

### QUESTION:
{question}

### INSTRUCTIONS:
- Provide an exact, direct answer.
- If code is requested, provide the complete, clean code snippet with explanations.
- Cite the Experiment Number and relevant file names from the context.
"""
        return {
            "question": question,
            "engine": db_engine,
            "matches": matches,
            "context": full_context,
            "prompt": prompt
        }

