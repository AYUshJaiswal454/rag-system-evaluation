from rag_system.chunkers import chunk_text
from pypdf import PdfReader

# Load PDF file
reader = PdfReader("homework-webD.pdf")
# Extract text from PDF
text = ""

for page in reader.pages:
    text += page.extract_text() or ""

# Print extracted text
# Create semantic chunks
chunks = chunk_text(text)

# Display chunks
print(f"Total chunks: {len(chunks)}")

for i, chunk in enumerate(chunks):
    print(f"\n--- Chunk {i+1} ---")
    print(chunk)
