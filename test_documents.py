import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

documents = [
    "RAG retrieves information from documents.",
    "FastAPI is used to build Python APIs.",
    "ChromaDB stores vector embeddings."
]

vectors = embeddings.embed_documents(documents)

print("Number of documents:", len(vectors))
print("Dimensions of first vector:", len(vectors[0]))