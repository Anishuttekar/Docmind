
import os
from dotenv import load_dotenv

from rank_bm25 import BM25Okapi
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


load_dotenv()


# 1. Initialize the reranker model
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


# 2. Initialize Gemini embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)


# 3. Load existing ChromaDB collection
vectorstore = Chroma(
    collection_name="documind_resume",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


# 4. Retrieve all stored document chunks
data = vectorstore.get(include=["documents", "metadatas"])

documents = data["documents"]
metadatas = data["metadatas"]


# 5. Convert chunks into LangChain Documents
all_docs = [
    Document(
        page_content=documents[i],
        metadata=metadatas[i]
    )
    for i in range(len(documents))
]


# 6. Build BM25 index
tokenized_documents = [
    doc.page_content.lower().split()
    for doc in all_docs
]

bm25 = BM25Okapi(tokenized_documents)


# 7. Vector Search
def vector_search(query, k=3):

    return vectorstore.similarity_search(
        query,
        k=k
    )


# 8. BM25 Search
def bm25_search(query, k=3):

    tokenized_query = query.lower().split()

    scores = bm25.get_scores(tokenized_query)

    top_indices = scores.argsort()[::-1][:k]

    return [
        all_docs[i]
        for i in top_indices
    ]


# 9. Reciprocal Rank Fusion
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


# 10. Hybrid Search
def hybrid_search(query, k=3):

    vector_results = vector_search(query, k)
    bm25_results = bm25_search(query, k)

    fused_results = reciprocal_rank_fusion(
        [vector_results, bm25_results]
    )

    return fused_results[:k]


# 11. Reranking
def rerank_documents(query, documents, top_n=5):

    if not documents:
        return []

    pairs = [
        (query, doc.page_content)
        for doc in documents
    ]

    scores = reranker.predict(pairs)

    ranked_documents = sorted(
        zip(scores, documents),
        key=lambda x: x[0],
        reverse=True
    )

    return [
        doc
        for score, doc in ranked_documents[:top_n]
    ]


# 12. Hybrid Search + Reranking
def hybrid_rerank_search(query, retrieve_k=20, top_n=5):

    # Retrieve candidates using hybrid search
    candidates = hybrid_search(query, k=retrieve_k)

    # Rerank retrieved candidates
    ranked_documents = rerank_documents(
        query,
        candidates,
        top_n=top_n
    )

    return ranked_documents


# 13. Test Hybrid Search + Reranking
if __name__ == "__main__":

    query = "How does Raseed process financial transaction data?"

    reranked_results = hybrid_rerank_search(
        query,
        retrieve_k=20,
        top_n=5
    )

    print("\n========== HYBRID + RERANKING RESULTS ==========")

    for rank, doc in enumerate(reranked_results, start=1):

        print(f"\nRank: {rank}")
        print("Page:", doc.metadata.get("page_label"))
        print("Content:", doc.page_content[:300])

    print("\n================================================")
