"""
RAG Chatbot Evaluator
=====================

Measures how well your PDF RAG chatbot works:

  Retrieval  -> Hit Rate@K, MRR@K   (did we fetch the right chunks?)
  Generation -> Groundedness, Correctness (judged by Gemini)
  Behaviour  -> Refusal Rate, Refusal Accuracy (does it say "I don't know" at the right time?)
  System     -> Average Cost, Average Delay

How to use (from the "Gen AI" folder):
  1. Open "Gen AI/.env" and paste your Gemini API key
  2. source venv/bin/activate
  3. python rag_system/evaluation/rag_evaluation.py --show-ids
       -> see which chunk IDs come back, copy the right ones into eval_dataset.json
  4. python rag_system/evaluation/rag_evaluation.py
       -> full evaluation, results saved in evaluation/evaluation_results/
"""

import os
import json
import re
import csv
import time
from statistics import mean

from dotenv import load_dotenv

load_dotenv()


# ----------------------------------------
# 1. GEMINI EVALUATOR SETUP
# ----------------------------------------

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

# Free-tier Gemini allows only a few requests per minute,
# so we wait a little between judge calls.
JUDGE_DELAY_SECONDS = float(os.getenv("JUDGE_DELAY_SECONDS", "4"))
JUDGE_MAX_RETRIES = 3

_client = None


def get_client():
    """
    Creates the Gemini client only when we first need it.
    (So the retrieval metrics still work and can be tested without an API key.)
    """
    global _client
    if _client is None:
        from google import genai

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or api_key == "paste_your_key_here":
            raise RuntimeError(
                'GEMINI_API_KEY is missing. Open "Gen AI/.env" and paste your key.'
            )
        _client = genai.Client(api_key=api_key)
    return _client


# ----------------------------------------
# 2. RETRIEVAL METRICS
# ----------------------------------------

def hit_rate_at_k(retrieved_ids, relevant_ids, k=5):
    """
    1 if at least one relevant document is in the top K, else 0.
    Returns None when the question has no relevant documents
    (e.g. an out-of-scope question), so it does not unfairly pull
    the average down.
    """
    if not relevant_ids:
        return None

    relevant = set(relevant_ids)
    top_k = retrieved_ids[:k]
    return int(any(doc_id in relevant for doc_id in top_k))


def reciprocal_rank(retrieved_ids, relevant_ids, k=5):
    """
    1 / (rank of the first relevant document) inside the top K.
    Rank 1 -> 1.0, rank 2 -> 0.5, rank 3 -> 0.33 ... not found -> 0.0
    Returns None when the question has no relevant documents.
    """
    if not relevant_ids:
        return None

    relevant = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in relevant:
            return 1 / rank

    return 0.0


# ----------------------------------------
# 3. REFUSAL DETECTION
# ----------------------------------------

REFUSAL_PHRASES = [
    "i cannot answer",
    "i can't answer",
    "i can not answer",
    "i don't know",
    "i do not know",
    "not available in the document",
    "not mentioned in the document",
    "not found in the document",
    "not in the provided context",
    "not present in the context",
    "the context does not",
    "the document does not",
    "i cannot help with that",
    "i can't help with that",
    "i'm unable to answer",
    "i am unable to answer",
    "i don't have enough information",
    "i do not have enough information",
]


def detect_refusal(answer):
    """
    Basic keyword-based refusal detection.
    For production, use manual labels or an LLM judge.
    """
    if not answer:
        # An empty answer is treated as a refusal
        return True

    # Normalise curly apostrophes (’) to normal ones (')
    text = answer.lower().replace("’", "'")

    return any(phrase in text for phrase in REFUSAL_PHRASES)


# ----------------------------------------
# 4. GROUNDEDNESS AND CORRECTNESS (LLM JUDGE)
# ----------------------------------------

JUDGE_PROMPT = """
You are a strict evaluator for a RAG (Retrieval-Augmented Generation) chatbot.

QUESTION:
{question}

RETRIEVED DOCUMENT CONTEXT:
{context}

REFERENCE ANSWER:
{reference}

CHATBOT ANSWER:
{answer}

Evaluate these two metrics:

1. groundedness (0 to 1):
   What fraction of the claims in the CHATBOT ANSWER are supported by the
   RETRIEVED DOCUMENT CONTEXT? Use ONLY the context, not your own knowledge.
   1.0 = every claim is supported, 0.0 = nothing is supported.
   If the chatbot refuses or says it does not know, and makes no claims,
   give 1.0 (it did not invent anything).

2. correctness (0 to 1 or null):
   How well does the CHATBOT ANSWER match the meaning of the REFERENCE ANSWER?
   1.0 = same meaning, 0.5 = partly correct, 0.0 = wrong or missing.
   If the reference answer is "Not provided", return null. Do not guess.

Return ONLY valid JSON in exactly this format:
{{"groundedness": 0.0, "correctness": null, "reason": "Short explanation"}}
"""


FATAL_ERROR_CODES = {400, 401, 403, 404}   # bad request, bad key, no access, wrong model


def _is_fatal(error):
    """True for errors that retrying will never fix (wrong key, wrong model name...)."""
    return getattr(error, "code", None) in FATAL_ERROR_CODES


def _clamp_score(value):
    """Makes sure a score is a float between 0 and 1 (or None)."""
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, value))


def _parse_json(text):
    """
    Pulls the JSON object out of the model's reply,
    even if it is wrapped in ```json ... ``` fences.
    """
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Fallback: grab the first {...} block in the text
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def llm_judge(question, context, answer, reference_answer=None):
    """
    Uses Gemini to score groundedness and correctness (0 to 1).
    Retries on errors (rate limits, bad JSON). If all retries fail,
    returns None scores instead of crashing the whole evaluation.
    """
    from google.genai import types

    prompt = JUDGE_PROMPT.format(
        question=question,
        context=context if context.strip() else "No context was retrieved.",
        reference=reference_answer if reference_answer else "Not provided",
        answer=answer if answer else "(empty answer)",
    )

    config = types.GenerateContentConfig(
        temperature=0,                         # same input -> same score
        response_mime_type="application/json"  # ask Gemini for pure JSON
    )

    last_error = None

    for attempt in range(1, JUDGE_MAX_RETRIES + 1):
        try:
            response = get_client().models.generate_content(
                model=MODEL,
                contents=prompt,
                config=config,
            )
            data = _parse_json(response.text)

            correctness = _clamp_score(data.get("correctness"))
            if not reference_answer:
                correctness = None  # never trust a guess without a reference

            return {
                "groundedness": _clamp_score(data.get("groundedness")),
                "correctness": correctness,
                "reason": str(data.get("reason", "")),
            }

        except Exception as error:  # rate limit, network, bad JSON...
            if _is_fatal(error):
                raise RuntimeError(
                    f"Gemini error that retrying cannot fix: {error}\n"
                    "Check GEMINI_API_KEY and GEMINI_MODEL in your .env file."
                ) from error
            last_error = error
            wait = JUDGE_DELAY_SECONDS * (2 ** attempt)  # 8s, 16s, 32s
            print(f"  Judge attempt {attempt} failed: {error}. Retrying in {wait:.0f}s...")
            time.sleep(wait)

    return {
        "groundedness": None,
        "correctness": None,
        "reason": f"Judge failed after {JUDGE_MAX_RETRIES} attempts: {last_error}",
    }


# ----------------------------------------
# 5. HELPERS FOR RETRIEVED DOCUMENTS
# ----------------------------------------

def _doc_id(doc):
    """
    Gets the ID of a retrieved chunk.
    Works with plain dicts {"id": ..., "text": ...}
    and with LangChain Document objects (id stored in metadata).
    """
    if isinstance(doc, dict):
        return doc.get("id")

    metadata = getattr(doc, "metadata", {}) or {}
    if "id" in metadata:
        return metadata["id"]
    if "chunk_id" in metadata:
        return metadata["chunk_id"]
    if getattr(doc, "id", None):
        return doc.id
    # Last fallback: "file.pdf-page-3"
    return f"{metadata.get('source', 'doc')}-page-{metadata.get('page', '?')}"


def _doc_text(doc):
    """Gets the text of a chunk (dict or LangChain Document)."""
    if isinstance(doc, dict):
        return doc.get("text", "")
    return getattr(doc, "page_content", "")


def build_context(retrieved_docs):
    """Joins the chunks into one context string, with clear separators."""
    parts = []
    for i, doc in enumerate(retrieved_docs, start=1):
        parts.append(f"[Chunk {i} | id={_doc_id(doc)}]\n{_doc_text(doc)}")
    return "\n\n---\n\n".join(parts)


# ----------------------------------------
# 6. COMPLETE EVALUATION FOR ONE QUESTION
# ----------------------------------------

def evaluate_question(
    question,
    retrieved_docs,
    answer,
    relevant_doc_ids,
    reference_answer=None,
    k=5,
    cost=0.0,
    delay=0.0,
    was_refused=None,
    should_refuse=None,
):
    """
    Evaluates a single question.

    should_refuse: True if the bot SHOULD say "I don't know"
                   (question is not answerable from the PDF).
    """
    retrieved_ids = [_doc_id(doc) for doc in retrieved_docs]
    context = build_context(retrieved_docs)

    # Retrieval metrics
    hit = hit_rate_at_k(retrieved_ids, relevant_doc_ids, k)
    mrr = reciprocal_rank(retrieved_ids, relevant_doc_ids, k)

    # Refusal metric
    refusal = detect_refusal(answer) if was_refused is None else bool(was_refused)

    refusal_correct = None
    if should_refuse is not None:
        refusal_correct = int(refusal == bool(should_refuse))

    # LLM evaluation
    judged = llm_judge(question, context, answer, reference_answer)

    return {
        "question": question,
        "answer": answer,
        "retrieved_ids": retrieved_ids,
        "hit_rate_at_k": hit,
        "mrr": mrr,
        "groundedness": judged["groundedness"],
        "correctness": judged["correctness"],
        "refusal": int(refusal),
        "refusal_correct": refusal_correct,
        "cost": cost,
        "delay_seconds": round(delay, 3),
        "judge_reason": judged.get("reason", ""),
    }


# ----------------------------------------
# 7. EVALUATE MULTIPLE QUESTIONS
# ----------------------------------------

def load_dataset(path):
    """
    Loads test questions from a JSON file. Each item looks like:
    {
      "question": "...",
      "relevant_doc_ids": ["chunk_3"],
      "reference_answer": "...",
      "should_refuse": false
    }
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_evaluation(dataset, rag_fn, k=5):
    """
    Runs your chatbot on every question and evaluates it.

    rag_fn(question) must return a dict:
        {
          "answer": "chatbot answer",
          "retrieved_docs": [ {"id": ..., "text": ...}, ... ]   # or LangChain Documents
          "cost": 0.0          # optional
        }
    """
    results = []
    total = len(dataset)

    for i, item in enumerate(dataset, start=1):
        question = item["question"]
        print(f"[{i}/{total}] {question}")

        # Time only the chatbot, not the judge
        start = time.perf_counter()
        try:
            output = rag_fn(question)
        except Exception as error:
            if _is_fatal(error):
                raise RuntimeError(
                    f"Gemini error that retrying cannot fix: {error}\n"
                    "Check GEMINI_API_KEY and GEMINI_MODEL in your .env file."
                ) from error
            print(f"  Chatbot crashed: {error}")
            output = {"answer": "", "retrieved_docs": []}
        delay = time.perf_counter() - start

        result = evaluate_question(
            question=question,
            retrieved_docs=output.get("retrieved_docs", []),
            answer=output.get("answer", ""),
            relevant_doc_ids=item.get("relevant_doc_ids", []),
            reference_answer=item.get("reference_answer"),
            k=k,
            cost=output.get("cost", 0.0),
            delay=delay,
            was_refused=item.get("was_refused"),
            should_refuse=item.get("should_refuse"),
        )
        results.append(result)

        # Stay under the Gemini rate limit
        if i < total:
            time.sleep(JUDGE_DELAY_SECONDS)

    return results


def calculate_summary(results):

    def average_metric(key):
        values = [r.get(key) for r in results if r.get(key) is not None]
        return round(mean(values), 4) if values else None

    costs = [r.get("cost") or 0.0 for r in results]

    return {
        "Hit Rate at K": average_metric("hit_rate_at_k"),
        "MRR": average_metric("mrr"),
        "Groundedness": average_metric("groundedness"),
        "Correctness": average_metric("correctness"),
        "Refusal Rate": average_metric("refusal"),
        "Refusal Accuracy": average_metric("refusal_correct"),
        "Average Cost": average_metric("cost"),
        "Total Cost": round(sum(costs), 6),
        "Average Delay (seconds)": average_metric("delay_seconds"),
        "Total Questions": len(results),
    }


# ----------------------------------------
# 8. DISPLAY AND SAVE RESULTS
# ----------------------------------------

def _fmt(value):
    if isinstance(value, float):
        return f"{value:.3f}"
    return value


def display_results(results):

    print("\n========== RAG EVALUATION ==========\n")

    for i, result in enumerate(results, start=1):
        print(f"\nQuestion {i}: {result['question']}")
        for key, value in result.items():
            if key not in ("question", "answer"):
                print(f"  {key}: {_fmt(value)}")

    summary = calculate_summary(results)

    print("\n========== FINAL SUMMARY ==========\n")

    for metric, score in summary.items():
        shown = "N/A" if score is None else _fmt(score)
        print(f"{metric}: {shown}")

    return summary


def save_results(results, summary, folder="evaluation_results"):
    """Saves full results to JSON and a per-question table to CSV."""
    os.makedirs(folder, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")

    json_path = os.path.join(folder, f"results_{stamp}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2, ensure_ascii=False)

    csv_path = os.path.join(folder, f"results_{stamp}.csv")
    if results:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            for r in results:
                row = dict(r)
                row["retrieved_ids"] = ", ".join(str(x) for x in r["retrieved_ids"])
                writer.writerow(row)

    print(f"\nSaved: {json_path}")
    print(f"Saved: {csv_path}")


# ----------------------------------------
# 9. CONNECTED TO YOUR PIPELINE
#    (same steps as rag_system/test_vector_db.py)
#    PDF -> chunk_text -> create_embeddings -> ChromaVectorDB -> Gemini answer
# ----------------------------------------

import sys

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))           # .../Gen AI/rag_system/evaluation
PROJECT_ROOT = os.path.dirname(os.path.dirname(EVAL_DIR))       # .../Gen AI
sys.path.insert(0, PROJECT_ROOT)                                # so "import rag_system" works

# Load .env from the "Gen AI" folder, wherever you run the script from
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
MODEL = os.getenv("GEMINI_MODEL", MODEL)

PDF_PATH = os.path.join(PROJECT_ROOT, "homework-webD.pdf")
TOP_K = 3
_db = None


def get_db():
    """Reads the PDF, chunks it, embeds it and stores it in ChromaDB (only once)."""
    global _db
    if _db is None:
        from pypdf import PdfReader
        from rag_system.chunkers import chunk_text
        from rag_system.embeddings import create_embeddings
        from rag_system.vector_dbs import ChromaVectorDB

        print(f"Indexing {os.path.basename(PDF_PATH)} ...")
        reader = PdfReader(PDF_PATH)
        text = "".join((page.extract_text() or "") for page in reader.pages)

        chunks = chunk_text(text)
        embeddings = create_embeddings(chunks)

        # Separate collection, so evaluation never mixes with your other data
        _db = ChromaVectorDB(
            collection_name="rag_evaluation",
            persist_dir=os.path.join(PROJECT_ROOT, "chroma_db"),
        )
        _db.add_chunks(chunks, embeddings)
        print(f"Indexed {len(chunks)} chunks.\n")
    return _db


def retrieve(question):
    from rag_system.embeddings import create_embeddings

    query_embedding = create_embeddings([question])[0]
    return get_db().search(query_embedding, top_k=TOP_K)   # [{"id", "text", "similarity", ...}]


ANSWER_PROMPT = """You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, reply exactly: "I don't know based on the document."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""


def my_rag_chatbot(question):
    """Retrieves chunks, asks Gemini, and returns what the evaluator needs."""
    matches = retrieve(question)
    context = "\n\n---\n\n".join(m["text"] for m in matches)

    response = get_client().models.generate_content(
        model=MODEL,
        contents=ANSWER_PROMPT.format(context=context, question=question),
    )

    return {
        "answer": response.text or "",
        "retrieved_docs": matches,
        "cost": 0.0,
    }


def show_retrieved_ids(dataset):
    """
    Helper: prints which chunk IDs your retriever returns for each question.
    Use this to fill "relevant_doc_ids" in eval_dataset.json.
    Run:  python rag_evaluation.py --show-ids
    """
    for item in dataset:
        print(f"\nQ: {item['question']}")
        for rank, match in enumerate(retrieve(item["question"]), start=1):
            snippet = match["text"][:100].replace("\n", " ")
            print(f"  {rank}. {match['id']}  (sim {match.get('similarity', 0):.3f})  {snippet}...")


# ----------------------------------------
# 10. MAIN
# ----------------------------------------

if __name__ == "__main__":
    dataset = load_dataset(os.path.join(EVAL_DIR, "eval_dataset.json"))

    if "--show-ids" in sys.argv:
        show_retrieved_ids(dataset)
        sys.exit(0)

    get_db()  # build the index first, so its time is not counted as answer delay

    results = run_evaluation(dataset, my_rag_chatbot, k=TOP_K)
    summary = display_results(results)
    save_results(results, summary, folder=os.path.join(EVAL_DIR, "evaluation_results"))
