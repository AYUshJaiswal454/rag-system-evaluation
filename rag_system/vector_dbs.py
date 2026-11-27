
"""
Vector Database Implementations and Comparison
==============================================
Provides implementations for:
1. ChromaDB (persistent vector database)
2. FAISS (fast similarity search)

This version works with:
- Semantic chunking that returns List[str]
- Embeddings that return NumPy arrays
"""

import os
import numpy as np
from typing import List, Dict, Any, Optional


class ChromaVectorDB:
    """
    ChromaDB vector store adapter.

    Features:
    - Persistent local storage
    - Similarity search
    - Document storage
    """

    def __init__(
        self,
        collection_name: str = "web_designing_lab",
        persist_dir: Optional[str] = "./chroma_db"
    ):
        import chromadb

        if persist_dir:
            os.makedirs(persist_dir, exist_ok=True)
            self.client = chromadb.PersistentClient(path=persist_dir)
        else:
            self.client = chromadb.Client()

        # Reuse the collection if it already exists.
        # This avoids deleting previously stored data.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={
                "description": "Web Designing Workshop BCS-353 RAG Index",
                "hnsw:space": "cosine"
            }
        )

    def add_chunks(self, chunks: List[str], embeddings: np.ndarray):
        """
        Store text chunks and their embeddings in ChromaDB.
        """

        if len(chunks) != len(embeddings):
            raise ValueError(
                "The number of chunks must match the number of embeddings."
            )

        if not chunks:
            print("No chunks to store.")
            return

        # Use stable IDs based on chunk position.
        ids = [f"chunk_{i}" for i in range(len(chunks))]

        self.collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings.tolist()
        )

        print(f"{len(chunks)} chunks successfully stored in ChromaDB!")

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 3,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search ChromaDB using a query embedding.
        """

        query_emb = np.asarray(query_embedding).tolist()

        if len(np.shape(query_emb)) == 1:
            query_emb = [query_emb]

        total_items = self.collection.count()

        if total_items == 0:
            return []

        results = self.collection.query(
            query_embeddings=query_emb,
            n_results=min(top_k, total_items),
            where=filter_metadata if filter_metadata else None,
            include=["documents", "distances", "metadatas"]
        )

        formatted = []

        if results and results.get("documents"):
            documents = results["documents"][0]
            distances = results["distances"][0]
            metadatas = results["metadatas"][0]
            ids = results["ids"][0]

            for doc, distance, metadata, chunk_id in zip(
                documents, distances, metadatas, ids
            ):
                similarity = 1.0 - float(distance)

                formatted.append({
                    "id": chunk_id,
                    "text": doc,
                    "metadata": metadata,
                    "distance": round(float(distance), 4),
                    "similarity": round(similarity, 4)
                })

        return formatted


class FAISSVectorDB:
    """
    FAISS vector database adapter.

    Features:
    - Fast similarity search
    - In-memory vector index
    - Cosine similarity using normalized embeddings
    """

    def __init__(
        self,
        dimension: int = 384,
        index_file: Optional[str] = "./faiss_index.bin"
    ):
        import faiss

        self.dimension = dimension
        self.index_file = index_file

        self.index = faiss.IndexFlatIP(dimension)
        self.chunks_store: List[Dict[str, Any]] = []

    def add_chunks(self, chunks: List[str], embeddings: np.ndarray):
        """
        Add text chunks and embeddings to the FAISS index.
        """

        import faiss

        if len(chunks) != len(embeddings):
            raise ValueError(
                "The number of chunks must match the number of embeddings."
            )

        if not chunks:
            print("No chunks to add.")
            return

        embs = np.asarray(embeddings).copy().astype("float32")

        if embs.shape[1] != self.dimension:
            raise ValueError(
                f"Expected embedding dimension {self.dimension}, "
                f"but received {embs.shape[1]}."
            )

        faiss.normalize_L2(embs)
        self.index.add(embs)

        for i, chunk in enumerate(chunks):
            self.chunks_store.append({
                "id": f"chunk_{len(self.chunks_store) + i}",
                "text": chunk,
                "metadata": {}
            })

        print(f"{len(chunks)} chunks successfully stored in FAISS!")

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 3,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search FAISS using a query embedding.
        """

        import faiss

        if self.index.ntotal == 0:
            return []

        query = np.asarray(query_embedding).copy().astype("float32")

        if len(query.shape) == 1:
            query = np.expand_dims(query, axis=0)

        if query.shape[1] != self.dimension:
            raise ValueError(
                f"Expected query dimension {self.dimension}, "
                f"but received {query.shape[1]}."
            )

        faiss.normalize_L2(query)

        k = min(
            top_k * 3 if filter_metadata else top_k,
            self.index.ntotal
        )

        similarities, indices = self.index.search(query, k)

        matches = []

        for similarity, idx in zip(similarities[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks_store):
                continue

            item = self.chunks_store[idx]

            if filter_metadata:
                match_filter = all(
                    item["metadata"].get(key) == value
                    for key, value in filter_metadata.items()
                )

                if not match_filter:
                    continue

            matches.append({
                "id": item["id"],
                "text": item["text"],
                "metadata": item["metadata"],
                "similarity": round(float(similarity), 4)
            })

            if len(matches) >= top_k:
                break

        return matches


def get_vector_db_comparison() -> Dict[str, Dict[str, str]]:
    """
    Compare different vector database technologies.
    """

    return {
        "ChromaDB": {
            "Type": "Embedded / In-Process",
            "Persistence": "Local disk storage",
            "Filtering": "Metadata filtering",
            "Best For": "Prototyping, desktop applications and RAG experiments."
        },

        "FAISS": {
            "Type": "Vector Search Library",
            "Persistence": "File-based index serialization",
            "Filtering": "Post-filtering",
            "Best For": "Fast similarity search and large vector datasets."
        },

        "Qdrant": {
            "Type": "Dedicated Vector Database",
            "Persistence": "On-disk storage",
            "Filtering": "Metadata filtering",
            "Best For": "Production applications and hybrid search."
        },

        "LanceDB": {
            "Type": "Embedded / Serverless",
            "Persistence": "Local disk or cloud storage",
            "Filtering": "SQL-like filtering",
            "Best For": "Multimodal RAG and serverless applications."
        }
    }
