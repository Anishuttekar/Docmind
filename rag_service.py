
import os
import logging

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

from hybrid import hybrid_rerank_search


# ==========================================
# 1. Initialize logging
# ==========================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# ==========================================
# 2. Load environment variables
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")


# ==========================================
# 3. Initialize Gemini LLM
# ==========================================

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
    timeout=60,
    max_retries=2
)


# ==========================================
# 4. Create prompt template
# ==========================================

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


# ==========================================
# 5. Helper function to extract answer
# ==========================================

def extract_answer(response):

    if isinstance(response.content, str):
        return response.content

    if isinstance(response.content, list):

        return "\n".join(
            block["text"]
            for block in response.content
            if isinstance(block, dict)
            and block.get("type") == "text"
        )

    return str(response.content)


# ==========================================
# 6. Ask a question about a document
# ==========================================

def ask_question(question: str, document_id: str = None):

    try:

        # Retrieve relevant chunks
        results = hybrid_rerank_search(
            question,
            retrieve_k=20,
            top_n=5,
            document_id=document_id
        )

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

        formatted_prompt = prompt.format(
            context=context,
            question=question
        )

        # Generate answer
        response = llm.invoke(formatted_prompt)

        answer = extract_answer(response)

        # Collect source pages
        source_pages = sorted(set(
            doc.metadata.get("page_label")
            for doc in results
            if doc.metadata.get("page_label") is not None
        ))

        return {
            "question": question,
            "answer": answer,
            "sources": [
                f"Page {page}" for page in source_pages
            ]
        }

    except Exception:
        logger.exception("Error while generating document answer")

        raise RuntimeError(
            "Unable to generate an answer. Please try again later."
        )


# ==========================================
# 7. Stream an answer about a document
# ==========================================

def stream_question(question: str, document_id: str = None):

    try:

        # Retrieve relevant chunks
        results = hybrid_rerank_search(
            question,
            retrieve_k=20,
            top_n=5,
            document_id=document_id
        )

        if not results:
            yield "The information is not available in the document."
            return

        # Combine retrieved text
        context = "\n\n".join(
            doc.page_content for doc in results
        )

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

    except Exception:
        logger.exception("Error while streaming document answer")

        raise RuntimeError(
            "Unable to stream the answer. Please try again later."
        )
