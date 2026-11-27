
from rag_system.embeddings import create_embeddings

texts = [
    "Python is a programming language.",
    "Machine learning uses algorithms to learn from data.",
    "React is used for frontend development."
]

vectors = create_embeddings(texts)

print("Number of embeddings:", len(vectors))
print("Vector dimensions:", vectors.shape)
print("First embedding:", vectors[0])
