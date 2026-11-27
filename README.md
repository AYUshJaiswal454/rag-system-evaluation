# RAG System with Evaluation

A PDF question-answering chatbot built with **Retrieval-Augmented Generation (RAG)**, plus a full **evaluation framework** that measures how well it retrieves and answers.

Built by **Ayush Kumar**, B.Tech CSE (AI & ML).

## How it works

```
PDF ──► Extract text (pypdf) ──► Semantic chunking (LangChain SemanticChunker)
    ──► Embeddings (all-MiniLM-L6-v2) ──► ChromaDB vector store
    ──► Retrieve top-k chunks ──► Gemini answers using ONLY the retrieved context
```

## Evaluation metrics

| Metric | What it checks |
|---|---|
| **Hit Rate@K** | Is the correct chunk in the top K results? |
| **MRR@K** | How high up is the first correct chunk? |
| **Groundedness** | Is every claim in the answer supported by the retrieved context? (LLM judge) |
| **Correctness** | Does the answer match the reference answer? (LLM judge) |
| **Refusal Accuracy** | Does the bot say "I don't know" exactly when the PDF has no answer? |
| **Latency / Cost** | Average response time per question |

The judge uses Gemini with `temperature=0` and JSON output. Gemini calls retry automatically when the model is busy or rate-limited, and the run stops straight away on configuration errors such as a wrong API key or model name.

## Project structure

```
rag_system/
├── chunkers.py              # Semantic chunking
├── embeddings.py            # Sentence-Transformers embeddings
├── vector_dbs.py            # ChromaDB and FAISS stores
├── loaders.py, cleaners.py  # PDF loaders and text cleaning
├── test_vector_db.py        # End-to-end retrieval test
└── evaluation/
    ├── rag_evaluation.py    # Evaluation framework
    └── eval_dataset.json    # Test questions + reference answers
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.8-flash
```

## Run the evaluation

```bash
# 1. See which chunk IDs the retriever returns (to fill relevant_doc_ids)
python rag_system/evaluation/rag_evaluation.py --show-ids

# 2. Full evaluation; results are saved to rag_system/evaluation/evaluation_results/
python rag_system/evaluation/rag_evaluation.py
```

## Tech stack

Python · LangChain · Sentence-Transformers · ChromaDB · FAISS · Google Gemini API
