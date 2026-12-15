
from rank_bm25 import BM25Okapi
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

# 1. Initialize embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# 2. Load ChromaDB
vectorstore = Chroma(
    collection_name="documind_resume",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# 3. Retrieve all stored chunks
data = vectorstore.get(include=["documents", "metadatas"])

documents = data["documents"]
metadatas = data["metadatas"]

# 4. Create LangChain Document objects
from langchain_core.documents import Document

all_docs = [
    Document(
        page_content=documents[i],
        metadata=metadatas[i]
    )
    for i in range(len(documents))
]

# 5. Build BM25 index
tokenized_documents = [
    doc.page_content.lower().split()
    for doc in all_docs
]

bm25 = BM25Okapi(tokenized_documents)

# 6. Perform keyword search
query = "Raseed financial transaction data"

tokenized_query = query.lower().split()

scores = bm25.get_scores(tokenized_query)

# 7. Get top 3 results
top_indices = scores.argsort()[::-1][:3]

results = [all_docs[i] for i in top_indices]

# 8. Display results
print("\n========== BM25 RESULTS ==========")

for i, doc in enumerate(results):
    print(f"\n--- Result {i + 1} ---")
    print("Page:", doc.metadata.get("page_label"))
    print("Content:", doc.page_content)

print("\n==================================")
