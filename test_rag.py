
import os
from dotenv import load_dotenv

from rank_bm25 import BM25Okapi
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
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


# 3. Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY")
)


# 4. Load all document chunks for BM25
data = vectorstore.get(include=["documents", "metadatas"])

documents = data["documents"]
metadatas = data["metadatas"]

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


# 7. Hybrid Search
def hybrid_search(query, k=3):

    vector_results = vectorstore.similarity_search(
        query,
        k=k
    )

    tokenized_query = query.lower().split()

    bm25_scores = bm25.get_scores(tokenized_query)

    top_indices = bm25_scores.argsort()[::-1][:k]

    bm25_results = [
        all_docs[i]
        for i in top_indices
    ]

    fused_results = reciprocal_rank_fusion(
        [vector_results, bm25_results]
    )

    return fused_results[:k]


# 8. Create prompt template
prompt = ChatPromptTemplate.from_template("""
You are DocuMind, a document question-answering assistant.

Answer the question using ONLY the provided context.

If the answer is not available in the context,
say that the information is not available in the document.

Context:
{context}

Question:
{question}

Provide a clear and concise answer.
""")


# 9. Ask a question
question = "What is the user's bank account number?"


# 10. Retrieve chunks using hybrid search
results = hybrid_search(question, k=3)


print("\n========== HYBRID RETRIEVED CHUNKS ==========")

for i, doc in enumerate(results, start=1):

    print(f"\n--- Chunk {i} ---")
    print("Page:", doc.metadata.get("page_label"))
    print("Content:", doc.page_content)


# 11. Combine retrieved text
context = "\n\n".join(
    doc.page_content for doc in results
)


# 12. Generate prompt
formatted_prompt = prompt.format(
    context=context,
    question=question
)


# 13. Generate answer
response = llm.invoke(formatted_prompt)


# 14. Display answer
print("\nQuestion:", question)
print("\nAnswer:")

if isinstance(response.content, list):
    for block in response.content:
        if isinstance(block, dict) and block.get("type") == "text":
            print(block["text"])
else:
    print(response.content)


# 15. Display sources
print("\nSources:")

source_pages = sorted(set(
    doc.metadata.get("page_label")
    for doc in results
    if doc.metadata.get("page_label") is not None
))

for page in source_pages:
    print(f"Page: {page}")
