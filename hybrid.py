
import os
from dotenv import load_dotenv

from rank_bm25 import BM25Okapi
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document


load_dotenv()


# 1. Initialize Gemini embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)


# 2. Load existing ChromaDB collection
vectorstore = Chroma(
    collection_name="documind_resume",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


# 3. Retrieve all stored document chunks
data = vectorstore.get(include=["documents", "metadatas"])

documents = data["documents"]
metadatas = data["metadatas"]


# 4. Convert chunks into LangChain Documents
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


# 6. Reciprocal Rank Fusion
def reciprocal_rank_fusion(rankings, k=60):

    scores = {}

    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):

            doc_id = doc.page_content

            if doc_id not in scores:
                scores[doc_id] = {
                    "score": 0,
                    "document": doc
                }

            scores[doc_id]["score"] += 1 / (k + rank)

    fused_results = sorted(
        scores.values(),
        key=lambda x: x["score"],
        reverse=True
    )

    return [item["document"] for item in fused_results]


# 7. Hybrid search function
def hybrid_search(query, k=3):

    # Vector search
    vector_results = vectorstore.similarity_search(
        query,
        k=k
    )

    # BM25 search
    tokenized_query = query.lower().split()

    bm25_scores = bm25.get_scores(tokenized_query)

    top_indices = bm25_scores.argsort()[::-1][:k]

    bm25_results = [
        all_docs[i]
        for i in top_indices
    ]

    # Combine both rankings using RRF
    fused_results = reciprocal_rank_fusion(
        [vector_results, bm25_results]
    )

    return fused_results[:k]


# 8. Test hybrid search
query = "Explain how the financial transaction data was processed in the Raseed project."

results = hybrid_search(query, k=3)


# 9. Display results
print("\n========== HYBRID SEARCH RESULTS ==========")

for i, doc in enumerate(results, start=1):

    print(f"\n--- Result {i} ---")
    print("Page:", doc.metadata.get("page_label"))
    print("Content:", doc.page_content)

print("\n===========================================")
