
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Connect to existing ChromaDB
vectorstore = Chroma(
    collection_name="your_collection_name",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# 3. Create retriever
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# 4. Search documents
query = "Show me romantic songs"

results = retriever.invoke(query)

# 5. Display results
for i, doc in enumerate(results):
    print(f"\nResult {i+1}:")
    print(doc.page_content)

