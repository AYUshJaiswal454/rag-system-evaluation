
from sentence_transformers import SentenceTransformer


# Initialize embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Convert text into embeddings
def create_embeddings(texts):
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    return embeddings


# Generate embedding for a single query
def create_query_embedding(query):
    embedding = model.encode(
        query,
        convert_to_numpy=True
    )

    return embedding
