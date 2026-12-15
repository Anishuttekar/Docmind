
import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

text = "RAG retrieves information from documents before generating answers."

vector = embeddings.embed_query(text)

print("Embedding vector:", vector)
print("Vector dimensions:", len(vector))
