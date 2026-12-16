
import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

from hybrid import hybrid_rerank_search


# Load environment variables
load_dotenv()


# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY")
)


# Create prompt template
prompt = ChatPromptTemplate.from_template("""
You are DocuMind, a document question-answering assistant.

Answer the question using ONLY the provided context.

If the answer is not available in the context,
say that the information is not available in the document.

Do not make up facts or use outside knowledge.

Context:
{context}

Question:
{question}

Provide a clear and concise answer.
""")


# 1. Ask a question about a specific document
def ask_question(question: str, document_id: str = None):

    # Retrieve relevant chunks from the selected document
    results = hybrid_rerank_search(
        question,
        retrieve_k=20,
        top_n=5,
        document_id=document_id
    )

    # Handle empty retrieval results
    if not results:
        return {
            "question": question,
            "answer": "The information is not available in the document.",
            "sources": []
        }

    # Combine retrieved text
    context = "\n\n".join(
        doc.page_content for doc in results
    )

    # Generate prompt
    formatted_prompt = prompt.format(
        context=context,
        question=question
    )

    # Generate complete answer
    response = llm.invoke(formatted_prompt)

    # Extract answer text
    if isinstance(response.content, list):

        answer = "\n".join(
            block["text"]
            for block in response.content
            if isinstance(block, dict)
            and block.get("type") == "text"
        )

    else:
        answer = str(response.content)

    # Collect source pages
    source_pages = sorted(set(
        doc.metadata.get("page_label")
        for doc in results
        if doc.metadata.get("page_label") is not None
    ))

    # Return structured response
    return {
        "question": question,
        "answer": answer,
        "sources": [f"Page {page}" for page in source_pages]
    }


# 2. Stream an answer about a specific document
def stream_question(question: str, document_id: str = None):

    # Retrieve relevant chunks from the selected document
    results = hybrid_rerank_search(
        question,
        retrieve_k=20,
        top_n=5,
        document_id=document_id
    )

    # Handle empty retrieval results
    if not results:
        yield "The information is not available in the document."
        return

    # Combine retrieved text
    context = "\n\n".join(
        doc.page_content for doc in results
    )

    # Generate prompt
    formatted_prompt = prompt.format(
        context=context,
        question=question
    )

    # Stream answer from Gemini
    for chunk in llm.stream(formatted_prompt):

        if isinstance(chunk.content, str):
            yield chunk.content

        elif isinstance(chunk.content, list):

            for block in chunk.content:

                if isinstance(block, dict) and block.get("type") == "text":
                    yield block["text"]
