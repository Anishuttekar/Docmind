
import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

from hybrid import hybrid_rerank_search

load_dotenv()


# 1. Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY")
)


# 2. Create prompt template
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


# 3. Ask a question
question = "What is the user's bank account number?"


# 4. Retrieve chunks using Hybrid Search + Reranking
results = hybrid_rerank_search(
    question,
    retrieve_k=20,
    top_n=5
)


print("\n========== RERANKED RETRIEVED CHUNKS ==========")

for i, doc in enumerate(results, start=1):

    print(f"\n--- Chunk {i} ---")
    print("Page:", doc.metadata.get("page_label"))
    print("Content:", doc.page_content)


# 5. Combine retrieved text
context = "\n\n".join(
    doc.page_content for doc in results
)


# 6. Generate prompt
formatted_prompt = prompt.format(
    context=context,
    question=question
)


# 7. Generate answer
response = llm.invoke(formatted_prompt)


# 8. Display answer
print("\nQuestion:", question)
print("\nAnswer:")

if isinstance(response.content, list):

    for block in response.content:

        if isinstance(block, dict) and block.get("type") == "text":
            print(block["text"])

else:
    print(response.content)


# 9. Display sources
print("\nSources:")

source_pages = sorted(set(
    doc.metadata.get("page_label")
    for doc in results
    if doc.metadata.get("page_label") is not None
))

for page in source_pages:
    print(f"Page: {page}")
