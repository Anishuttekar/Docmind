import os
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

# 1. Initialize Gemini embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# 2. Create sample documents
documents = [
    "RAG retrieves relevant information from documents.",
    "FastAPI is used to build Python backend APIs.",
    "ChromaDB stores and searches vector embeddings."
]

# 3. Create ChromaDB vector store
vectorstore = Chroma.from_texts(
    texts=documents,
    embedding=embeddings,
    persist_directory="./chroma_db",
    collection_name="documind_test"
)

print("Documents stored successfully!")

# 4. Search for relevant documents
query = "What is used to build backend APIs?"

results = vectorstore.similarity_search(query, k=2)

# 5. Display results
print("\nSearch results:")

for i, doc in enumerate(results, start=1):
    print(f"\nResult {i}:")
    print(doc.page_content)