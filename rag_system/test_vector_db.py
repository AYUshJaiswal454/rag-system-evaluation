
from rag_system.chunkers import chunk_text
from rag_system.embeddings import create_embeddings
from rag_system.vector_dbs import ChromaVectorDB
from pypdf import PdfReader

# Step 1: Read the PDF
reader = PdfReader("homework-webD.pdf")

text = ""

for page in reader.pages:
    text += page.extract_text() or ""

print("PDF text extracted successfully!")

# Step 2: Create semantic chunks
chunks = chunk_text(text)

print("Total chunks:", len(chunks))

# Step 3: Generate embeddings
embeddings = create_embeddings(chunks)

print("Embedding shape:", embeddings.shape)

# Step 4: Store chunks in ChromaDB
db = ChromaVectorDB()

db.add_chunks(chunks, embeddings)

# Step 5: Search the database
query = "What is the music playlist project?"

query_embedding = create_embeddings([query])[0]

results = db.search(query_embedding, top_k=3)

# Step 6: Display results
print("\nSearch Results:")

for result in results:
    print("\nSimilarity:", result["similarity"])
    print("Text:", result["text"])
