
import os
import re

from dotenv import load_dotenv

from rank_bm25 import BM25Okapi
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


# Load environment variables
load_dotenv()


# 1. Initialize the reranker model
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# 2. Initialize Gemini embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)


# 3. Initialize ChromaDB
vectorstore = Chroma(
    collection_name="documind_resume",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


# 4. Retrieve documents dynamically
def get_documents(document_id=None):

    if document_id:
        data = vectorstore.get(
            where={"file_hash": document_id},
            include=["documents", "metadatas"]
        )
    else:
        data = vectorstore.get(
            include=["documents", "metadatas"]
        )

    documents = data["documents"]
    metadatas = data["metadatas"]

    all_docs = [
        Document(
            page_content=documents[i],
            metadata=metadatas[i]
        )
        for i in range(len(documents))
    ]

    return all_docs


# 5. Vector Search
def vector_search(query, k=3, document_id=None):

    if document_id:
        return vectorstore.similarity_search(
            query,
            k=k,
            filter={"file_hash": document_id}
        )

    return vectorstore.similarity_search(
        query,
        k=k
    )


# 6. Improved text tokenization for BM25
def tokenize_text(text):

    tokens = re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )

    return tokens


# 7. BM25 Search
def bm25_search(query, k=3, document_id=None):

    # Retrieve only selected document chunks
    all_docs = get_documents(document_id)

    if not all_docs:
        return []

    # Tokenize document chunks
    tokenized_documents = [
        tokenize_text(doc.page_content)
        for doc in all_docs
    ]

    # Initialize BM25
    bm25 = BM25Okapi(tokenized_documents)

    # Tokenize search query
    tokenized_query = tokenize_text(query)

    if not tokenized_query:
        return []

    # Calculate relevance scores
    scores = bm25.get_scores(tokenized_query)

    # Sort documents by relevance score
    top_indices = scores.argsort()[::-1][:k]

    # Return only documents with positive relevance scores
    results = [
        all_docs[i]
        for i in top_indices
        if scores[i] > 0
    ]

    return results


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

    return [
        item["document"]
        for item in fused_results
    ]


# 9. Hybrid Search
def hybrid_search(query, k=3, document_id=None):

    vector_results = vector_search(
        query,
        k=k,
        document_id=document_id
    )

    bm25_results = bm25_search(
        query,
        k=k,
        document_id=document_id
    )

    fused_results = reciprocal_rank_fusion(
        [vector_results, bm25_results]
    )

    return fused_results[:k]


# 10. Reranking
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


# 11. Hybrid Search + Reranking
def hybrid_rerank_search(
    query,
    retrieve_k=20,
    top_n=5,
    document_id=None
):

    candidates = hybrid_search(
        query,
        k=retrieve_k,
        document_id=document_id
    )

    ranked_documents = rerank_documents(
        query,
        candidates,
        top_n=top_n
    )

    return ranked_documents


# 12. Test Document-Specific Hybrid Search
if __name__ == "__main__":

    query = "How does Raseed process financial transaction data?"

    # SHA-256 hash of the uploaded resume
    document_id = (
        "3c0193dc2347f3ca26a2a177f55c3316"
        "d6921a773ced56aa05ce6d1d60bf9d6e"
    )

    reranked_results = hybrid_rerank_search(
        query,
        retrieve_k=20,
        top_n=5,
        document_id=document_id
    )

    print("\n========== FILTERED HYBRID RESULTS ==========")

    print("Document ID:", document_id)

    for rank, doc in enumerate(reranked_results, start=1):

        print(f"\nRank: {rank}")
        print("Page:", doc.metadata.get("page_label"))
        print("File hash:", doc.metadata.get("file_hash"))
        print("Content:", doc.page_content[:300])

    print("\n=============================================")
