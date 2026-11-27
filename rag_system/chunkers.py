# """
# Chunking Strategies Comparison and Implementations
# ==================================================
# Demonstrates and compares 4 chunking methods:
# 1. Fixed-Size Chunking (Character-based with sliding overlap window)
# 2. Recursive Character Text Splitting (Hierarchical boundary splitting)
# 3. Semantic Chunking (Splitting based on sentence embedding cosine similarity)
# 4. Document-Structure Chunking (BEST METHOD - Section & Experiment aware)
# """

# import re
# import numpy as np
# from typing import List, Dict, Any, Optional
# from dataclasses import dataclass, field
# from .loaders import LoadedPage


# @dataclass
# class TextChunk:
#     chunk_id: str
#     text: str
#     method: str
#     metadata: Dict[str, Any] = field(default_factory=dict)

#     @property
#     def char_count(self) -> int:
#         return len(self.text)

#     @property
#     def word_count(self) -> int:
#         return len(self.text.split())


# # ============================================================================
# # Method 1: Fixed-Size Chunking
# # ============================================================================
# class FixedSizeChunker:
#     """
#     Splits text into fixed character counts with a sliding overlap window.
#     Naive, fast, but risks cutting sentences, code tags, and thoughts in half.
#     """
#     def __init__(self, chunk_size: int = 600, chunk_overlap: int = 100):
#         self.chunk_size = chunk_size
#         self.chunk_overlap = chunk_overlap

#     def chunk(self, text: str, base_metadata: Optional[Dict[str, Any]] = None) -> List[TextChunk]:
#         chunks = []
#         start = 0
#         text_len = len(text)
#         idx = 0

#         while start < text_len:
#             end = min(start + self.chunk_size, text_len)
#             chunk_content = text[start:end].strip()
#             if chunk_content:
#                 meta = dict(base_metadata or {})
#                 meta.update({
#                     "start_idx": start,
#                     "end_idx": end,
#                     "chunk_size": len(chunk_content)
#                 })
#                 chunks.append(TextChunk(
#                     chunk_id=f"fixed_{idx}",
#                     text=chunk_content,
#                     method="fixed_size",
#                     metadata=meta
#                 ))
#                 idx += 1
#             if end == text_len:
#                 break
#             start += (self.chunk_size - self.chunk_overlap)
#         return chunks


# # ============================================================================
# # Method 2: Recursive Character Text Splitting
# # ============================================================================
# class RecursiveCharacterChunker:
#     """
#     Splits text hierarchically using a prioritized list of separators:
#     ['\\n\\n', '\\n', '. ', ' ', '']
#     Tries to keep paragraphs, then sentences, then words intact within chunk_size.
#     """
#     def __init__(self, chunk_size: int = 700, chunk_overlap: int = 100):
#         self.chunk_size = chunk_size
#         self.chunk_overlap = chunk_overlap
#         self.separators = ["\n\n", "\n", ". ", " ", ""]

#     def _split_text(self, text: str, separators: List[str]) -> List[str]:
#         final_chunks = []
#         separator = separators[-1]
#         new_separators = []

#         for i, sep in enumerate(separators):
#             if sep == "":
#                 separator = ""
#                 break
#             if sep in text:
#                 separator = sep
#                 new_separators = separators[i + 1:]
#                 break

#         splits = text.split(separator) if separator else list(text)
#         good_splits = []

#         for s in splits:
#             if not s:
#                 continue
#             if len(s) < self.chunk_size:
#                 good_splits.append(s)
#             else:
#                 if new_separators:
#                     sub_splits = self._split_text(s, new_separators)
#                     good_splits.extend(sub_splits)
#                 else:
#                     good_splits.append(s)

#         # Merge splits up to chunk_size with overlap
#         merged = []
#         current = ""
#         for piece in good_splits:
#             if not current:
#                 current = piece
#             elif len(current) + len(piece) + len(separator) <= self.chunk_size:
#                 current += separator + piece
#             else:
#                 merged.append(current.strip())
#                 # Overlap logic
#                 overlap_text = current[-self.chunk_overlap:] if len(current) > self.chunk_overlap else ""
#                 current = (overlap_text + separator + piece).strip()
#         if current:
#             merged.append(current.strip())

#         return merged

#     def chunk(self, text: str, base_metadata: Optional[Dict[str, Any]] = None) -> List[TextChunk]:
#         raw_chunks = self._split_text(text, self.separators)
#         chunks = []
#         for idx, piece in enumerate(raw_chunks):
#             if piece:
#                 meta = dict(base_metadata or {})
#                 meta.update({"chunk_index": idx, "chunk_size": len(piece)})
#                 chunks.append(TextChunk(
#                     chunk_id=f"recursive_{idx}",
#                     text=piece,
#                     method="recursive_character",
#                     metadata=meta
#                 ))
#         return chunks


# # ============================================================================
# # Method 3: Semantic Chunking
# # ============================================================================
# class SemanticChunker:
#     """
#     Splits text by sentence embeddings:
#     1. Splits document into sentences.
#     2. Computes embedding vectors for adjacent sentences.
#     3. Calculates cosine similarity between sentence i and sentence i+1.
#     4. Splits at local similarity minima (semantic topic shifts).
#     """
#     def __init__(self, embedding_model=None, similarity_threshold: float = 0.65, max_chunk_size: int = 1000):
#         self.embedding_model = embedding_model
#         self.similarity_threshold = similarity_threshold
#         self.max_chunk_size = max_chunk_size

#     def _split_into_sentences(self, text: str) -> List[str]:
#         # Regex to split on sentence boundaries while keeping punctuation
#         sentences = re.split(r'(?<=[.!?])\s+', text)
#         return [s.strip() for s in sentences if s.strip()]

#     def chunk(self, text: str, base_metadata: Optional[Dict[str, Any]] = None) -> List[TextChunk]:
#         sentences = self._split_into_sentences(text)
#         if len(sentences) <= 1:
#             return [TextChunk(
#                 chunk_id="semantic_0",
#                 text=text,
#                 method="semantic",
#                 metadata=dict(base_metadata or {})
#             )]

#         # If embedding model provided, compute real cosine similarities
#         if self.embedding_model is not None:
#             embeddings = self.embedding_model.encode(sentences)
#             # Normalize embeddings
#             norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
#             norms[norms == 0] = 1.0
#             normed = embeddings / norms
#             # Cosine similarity between adjacent sentences
#             similarities = np.sum(normed[:-1] * normed[1:], axis=1)
#         else:
#             # Fallback heuristic similarity based on word overlap (Jaccard similarity)
#             similarities = []
#             for i in range(len(sentences) - 1):
#                 set_a = set(sentences[i].lower().split())
#                 set_b = set(sentences[i+1].lower().split())
#                 jaccard = len(set_a & set_b) / max(len(set_a | set_b), 1)
#                 similarities.append(jaccard)
#             similarities = np.array(similarities)

#         chunks = []
#         current_sentences = [sentences[0]]
#         current_len = len(sentences[0])
#         chunk_idx = 0

#         for i in range(len(similarities)):
#             sim = similarities[i]
#             next_sent = sentences[i+1]
#             next_len = len(next_sent)

#             # Split if semantic similarity is below threshold OR chunk exceeds max_size
#             if sim < self.similarity_threshold or (current_len + next_len > self.max_chunk_size):
#                 chunk_content = " ".join(current_sentences).strip()
#                 if chunk_content:
#                     meta = dict(base_metadata or {})
#                     meta.update({
#                         "chunk_index": chunk_idx,
#                         "sentence_count": len(current_sentences),
#                         "split_similarity": round(float(sim), 4)
#                     })
#                     chunks.append(TextChunk(
#                         chunk_id=f"semantic_{chunk_idx}",
#                         text=chunk_content,
#                         method="semantic",
#                         metadata=meta
#                     ))
#                     chunk_idx += 1
#                 current_sentences = [next_sent]
#                 current_len = next_len
#             else:
#                 current_sentences.append(next_sent)
#                 current_len += next_len

#         if current_sentences:
#             chunk_content = " ".join(current_sentences).strip()
#             meta = dict(base_metadata or {}) 
#             meta.update({
#                 "chunk_index": chunk_idx,
#                 "sentence_count": len(current_sentences)
#             })
#             chunks.append(TextChunk(
#                 chunk_id=f"semantic_{chunk_idx}",
#                 text=chunk_content,
#                 method="semantic",
#                 metadata=meta
#             ))

#         return chunks


# # ============================================================================
# # Method 4: Document-Structure Chunking (BEST METHOD)
# # ============================================================================
# class DocumentStructureChunker:
#     """
#     THE BEST METHOD FOR TECHNICAL / LAB / HIERARCHICAL DOCUMENTS.
    
#     Why this is the best method:
#     1. Preserves Complete Semantic Boundaries: Technical manuals are structured around
#        Experiments, Aims, Theories, Source Code Files, and Outputs.
#     2. Zero Code Fracturing: Never cuts a CSS rule, HTML document, or JS function mid-way.
#     3. Granular Searchable Metadata: Injects experiment_no, topic, code_filename, and section
#        directly into chunk metadata for high-precision hybrid filtering.
#     4. Eliminates Context Dilution: Related questions (e.g., 'What is the theory of Experiment 6?')
#        retrieve the exact self-contained experiment unit without surrounding noise.
#     """
#     def __init__(self, max_code_chunk_size: int = 1500):
#         self.max_code_chunk_size = max_code_chunk_size

#     def chunk_document(self, pages: List[LoadedPage]) -> List[TextChunk]:
#         # Merge pages into a coherent stream while keeping track of page ranges
#         full_text = "\n\n".join([f"[PAGE_{p.page_number}]\n{p.text}" for p in pages])
        
#         chunks = []
#         chunk_idx = 0

#         # Regex to detect Experiment headers
#         exp_pattern = re.compile(r'(EXPERIMENT\s+NO\.\s*(\d+))', re.IGNORECASE)
#         splits = exp_pattern.split(full_text)

#         # Handle Preface / Front Matter / Index before Experiment 1
#         if splits and not splits[0].strip().startswith("EXPERIMENT"):
#             front_text = splits[0].strip()
#             if front_text:
#                 # Subdivide front matter (e.g., INDEX, GENERAL INSTRUCTIONS)
#                 sections = re.split(r'\n(?=(?:INDEX|GENERAL\s+INSTRUCTIONS))', front_text)
#                 for sec in sections:
#                     sec_clean = re.sub(r'\[PAGE_\d+\]\s*', '', sec).strip()
#                     if sec_clean:
#                         title = "Front Matter"
#                         if "INDEX" in sec:
#                             title = "Index / List of Practicals"
#                         elif "GENERAL INSTRUCTIONS" in sec:
#                             title = "General Instructions & Folder Structure"
                        
#                         chunks.append(TextChunk(
#                             chunk_id=f"struct_{chunk_idx}",
#                             text=f"### {title}\n\n{sec_clean}",
#                             method="document_structure",
#                             metadata={
#                                 "section_type": "preface",
#                                 "title": title,
#                                 "experiment_no": 0,
#                                 "is_code": False
#                             }
#                         ))
#                         chunk_idx += 1

#         # Process each Experiment
#         # In re.split with 2 capture groups: [preface, 'EXPERIMENT NO. 1', '1', content1, 'EXPERIMENT NO. 2', '2', content2, ...]
#         i = 1
#         while i < len(splits):
#             header_str = splits[i]
#             exp_num = int(splits[i+1])
#             exp_body = splits[i+2]
#             i += 3

#             # Parse Experiment components: Aim, Theory, Programs, Output, Result
#             # Extract Aim
#             aim_match = re.search(r'Aim:\s*(.*?)(?=\n(?:Software Required|Theory|Program):|$)', exp_body, re.DOTALL)
#             aim_text = aim_match.group(1).strip() if aim_match else f"Experiment {exp_num}"
            
#             # Extract Theory
#             theory_match = re.search(r'Theory:\s*(.*?)(?=\n(?:Program|Output|Result):|$)', exp_body, re.DOTALL)
#             theory_text = theory_match.group(1).strip() if theory_match else ""

#             # Extract Output / Result
#             output_match = re.search(r'(?:Output|Result):\s*(.*?)(?=\nEXPERIMENT|$)', exp_body, re.DOTALL)
#             output_text = output_match.group(1).strip() if output_match else ""

#             # Unit 1: Aim + Theory Chunk
#             unit1_content = f"### {header_str}\n**Aim:** {aim_text}\n\n"
#             if theory_text:
#                 theory_clean = re.sub(r'\[PAGE_\d+\]\s*', '', theory_text).strip()
#                 unit1_content += f"**Theory & Concept:**\n{theory_clean}"
            
#             chunks.append(TextChunk(
#                 chunk_id=f"struct_exp{exp_num}_overview",
#                 text=unit1_content.strip(),
#                 method="document_structure",
#                 metadata={
#                     "section_type": "theory_and_aim",
#                     "experiment_no": exp_num,
#                     "title": aim_text[:80],
#                     "is_code": False
#                 }
#             ))
#             chunk_idx += 1

#             # Unit 2: Code files chunks (Preserve program files intact!)
#             prog_blocks = re.findall(r'(Program:\s*([a-zA-Z0-9_\-\.]+.*?)(?=\nProgram:|\nOutput:|\nResult:|\nEXPERIMENT|$))', exp_body, re.DOTALL)
#             for full_prog, prog_name in prog_blocks:
#                 prog_clean = re.sub(r'\[PAGE_\d+\]\s*', '', full_prog).strip()
#                 if prog_clean:
#                     prog_file = prog_name.split()[0].strip() if prog_name else "code"
#                     file_ext = prog_file.split(".")[-1] if "." in prog_file else "txt"
                    
#                     chunks.append(TextChunk(
#                         chunk_id=f"struct_exp{exp_num}_{prog_file.replace('.', '_')}",
#                         text=f"### {header_str} - Source Code: {prog_file}\n\n{prog_clean}",
#                         method="document_structure",
#                         metadata={
#                             "section_type": "source_code",
#                             "experiment_no": exp_num,
#                             "title": aim_text[:80],
#                             "filename": prog_file,
#                             "file_extension": file_ext,
#                             "is_code": True
#                         }
#                     ))
#                     chunk_idx += 1

#             # Unit 3: Output & Result chunk
#             if output_text:
#                 out_clean = re.sub(r'\[PAGE_\d+\]\s*', '', output_text).strip()
#                 chunks.append(TextChunk(
#                     chunk_id=f"struct_exp{exp_num}_result",
#                     text=f"### {header_str} - Output & Verification\n\n{out_clean}",
#                     method="document_structure",
#                     metadata={
#                         "section_type": "output_result",
#                         "experiment_no": exp_num,
#                         "title": aim_text[:80],
#                         "is_code": False
#                     }
#                 ))
#                 chunk_idx += 1

#         return chunks


# # ============================================================================
# # Quantitative Evaluation of Chunking Methods
# # ============================================================================
# def evaluate_chunking_methods(pages: List[LoadedPage], embedding_model=None) -> Dict[str, Any]:
#     """
#     Evaluates and benchmarks all 4 chunking methods on the provided document.
#     """
#     full_text = "\n\n".join([p.text for p in pages])
    
#     # Run Chunker 1: Fixed
#     fixed = FixedSizeChunker(chunk_size=600, chunk_overlap=100)
#     fixed_chunks = fixed.chunk(full_text)

#     # Run Chunker 2: Recursive
#     recursive = RecursiveCharacterChunker(chunk_size=700, chunk_overlap=100)
#     recursive_chunks = recursive.chunk(full_text)

#     # Run Chunker 3: Semantic
#     semantic = SemanticChunker(embedding_model=embedding_model, similarity_threshold=0.6)
#     # Sample 4000 chars for semantic speed
#     semantic_chunks = semantic.chunk(full_text[:4000])

#     # Run Chunker 4: Document Structure (Best)
#     struct = DocumentStructureChunker()
#     struct_chunks = struct.chunk_document(pages)

#     def stats(chunk_list: List[TextChunk]) -> Dict[str, Any]:
#         lens = [c.char_count for c in chunk_list]
#         return {
#             "total_chunks": len(chunk_list),
#             "avg_chars": round(float(np.mean(lens)), 1) if lens else 0,
#             "min_chars": int(np.min(lens)) if lens else 0,
#             "max_chars": int(np.max(lens)) if lens else 0,
#             "metadata_richness": "High" if any(c.metadata.get("experiment_no") for c in chunk_list) else "Low"
#         }

#     return {
#         "fixed_size": {
#             **stats(fixed_chunks),
#             "code_integrity": "Poor (cuts functions and tags at arbitrary byte positions)",
#             "boundary_type": "Arbitrary byte/char window"
#         },
#         "recursive_character": {
#             **stats(recursive_chunks),
#             "code_integrity": "Moderate (preserves paragraphs, but can split code across chunks)",
#             "boundary_type": "Hierarchical line/whitespace breaks"
#         },
#         "semantic": {
#             **stats(semantic_chunks),
#             "code_integrity": "Unpredictable (sentences in code are erratic)",
#             "boundary_type": "Embedding distance similarity drops"
#         },
#         "document_structure": {
#             **stats(struct_chunks),
#             "code_integrity": "Perfect (keeps entire HTML/CSS/JS file blocks intact with metadata)",
#             "boundary_type": "Semantic document hierarchy (Experiment > Aim > Code > Output)",
#             "is_best_method": True,
#             "verdict": "BEST METHOD: Maximizes retrieval precision, preserves full code context, enables metadata filtering."
#         }
#     }








from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

# Initialize embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create semantic chunker
text_splitter = SemanticChunker(
    embeddings,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=95
)

# Function to create semantic chunks
def chunk_text(text):
    chunks = text_splitter.create_documents([text])

    return [chunk.page_content for chunk in chunks]

