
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


# 6. Vector Search
def vector_search(query, k=3):

    return vectorstore.similarity_search(
        query,
        k=k
    )


# 7. BM25 Search
def bm25_search(query, k=3):

    tokenized_query = query.lower().split()

    scores = bm25.get_scores(tokenized_query)

    top_indices = scores.argsort()[::-1][:k]

    return [
        all_docs[i]
        for i in top_indices
    ]


# 8. Reciprocal Rank Fusion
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


# 9. Hybrid Search
def hybrid_search(query, k=3):

    vector_results = vector_search(query, k)
    bm25_results = bm25_search(query, k)

    fused_results = reciprocal_rank_fusion(
        [vector_results, bm25_results]
    )

    return fused_results[:k]


# 10. Compare all three methods
query = "BrainCon 2026 research paper under review"

vector_results = vector_search(query)
bm25_results = bm25_search(query)
hybrid_results = hybrid_search(query)


# 11. Display comparison
def display_results(title, results):

    print(f"\n========== {title} ==========")

    for i, doc in enumerate(results, start=1):

        print(f"\n--- Result {i} ---")
        print("Page:", doc.metadata.get("page_label"))
        print("Content:", doc.page_content[:300])

    print("\n================================")


display_results("VECTOR SEARCH", vector_results)

display_results("BM25 SEARCH", bm25_results)

display_results("HYBRID SEARCH", hybrid_results)
