import os
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

# Initialize embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# Load the existing ChromaDB collection
vectorstore = Chroma(
    collection_name="documind_test",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# Search previously stored documents
results = vectorstore.similarity_search(
    "What is RAG?",
    k=3
)

print("Retrieved documents from persistent storage:")

for doc in results:
    print("-", doc.page_content)