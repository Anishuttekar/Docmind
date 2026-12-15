import os
from dotenv import load_dotenv

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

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

# 4. Create prompt template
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

# 5. Ask a question
question = "Explain how the financial transaction data was processed in the Raseed project."

# 6. Retrieve relevant chunks
results = vectorstore.similarity_search(question, k=3)

print("\n========== RETRIEVED CHUNKS ==========")

for i, doc in enumerate(results):
    print(f"\n--- Chunk {i + 1} ---")
    print("Page:", doc.metadata.get("page_label"))
    print("Content:", doc.page_content)

print("\n======================================")

# 7. Combine retrieved text
context = "\n\n".join(
    [doc.page_content for doc in results]
)

# 8. Generate prompt
formatted_prompt = prompt.format(
    context=context,
    question=question
)

# 9. Generate answer
response = llm.invoke(formatted_prompt)

# 10. Display answer
print("\nQuestion:", question)
print("\nAnswer:")

if isinstance(response.content, list):
    for block in response.content:
        if block.get("type") == "text":
            print(block["text"])
else:
    print(response.content)

# 11. Display sources
print("\nSources:")

source_pages = sorted(set(
    doc.metadata.get("page_label")
    for doc in results
    if doc.metadata.get("page_label") is not None
))

for page in source_pages:
    print(f"Page: {page}")