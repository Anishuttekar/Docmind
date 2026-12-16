
import os
import re
import json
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
# 4. Main question-answering prompt
# ==========================================

prompt = ChatPromptTemplate.from_template("""
You are DocuMind, a document question-answering assistant.

Answer the question using ONLY the provided context.

Rules:
1. Use only information explicitly available in the context.
2. Do not use outside knowledge or invent facts.
3. If the answer is unavailable, return the exact fallback:
   The information is not available in the document.
4. Identify the chunk IDs that directly support your answer.
5. Do not cite a chunk unless it contains evidence supporting the answer.
6. If the answer is unavailable, return an empty list of chunk IDs.
7. Return valid JSON only. Do not include Markdown or code fences.

Required JSON format:
{{
    "answer": "Your answer here",
    "source_chunk_ids": [1, 2]
}}

Context:
{context}

Question:
{question}
""")


# ==========================================
# 5. Citation verification prompt
# ==========================================

verification_prompt = ChatPromptTemplate.from_template("""
You are a strict evidence verification system.

Check whether the supplied answer is fully supported by
the supplied cited document chunks.

Rules:
1. Use ONLY the cited chunks.
2. Every factual claim in the answer must be supported.
3. If even one important claim is unsupported, return UNSUPPORTED.
4. If the evidence is incomplete or ambiguous, return UNSUPPORTED.
5. Do not use outside knowledge.
6. Return exactly one word:
   SUPPORTED
   or
   UNSUPPORTED

Answer:
{answer}

Cited document chunks:
{context}
""")


# ==========================================
# 6. Separate prompt for streaming
# ==========================================

streaming_prompt = ChatPromptTemplate.from_template("""
You are DocuMind, a document question-answering assistant.

Answer the question using ONLY the provided context.

Rules:
1. Do not use outside knowledge.
2. Do not invent facts.
3. If the answer is unavailable, say exactly:
   "The information is not available in the document."

Context:
{context}

Question:
{question}

Provide a clear and concise answer.
""")


# ==========================================
# 7. Extract text from Gemini response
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
# 8. Normalize answer text
# ==========================================

def normalize_answer(answer):

    return " ".join(answer.split()).strip()


# ==========================================
# 9. Unsupported-answer fallback
# ==========================================

UNSUPPORTED_MESSAGE = (
    "The information is not available in the document."
)


def is_unsupported_answer(answer):

    return (
        "information is not available in the document"
        in answer.lower()
    )


# ==========================================
# 10. Prepare context with chunk IDs
# ==========================================

def prepare_context(results):

    context_parts = []
    chunk_map = {}

    for index, doc in enumerate(results, start=1):

        page = doc.metadata.get("page_label")

        if page is not None:
            page = str(page).strip()
        else:
            page = "Unknown"

        chunk_map[index] = {
            "page": page,
            "content": doc.page_content
        }

        context_parts.append(
            f"[Chunk ID: {index} | Source page: {page}]\n"
            f"{doc.page_content}"
        )

    context = "\n\n".join(context_parts)

    return context, chunk_map


# ==========================================
# 11. Parse structured Gemini response
# ==========================================

def parse_generated_response(raw_response):

    try:

        # Remove optional Markdown code fences

        cleaned = raw_response.strip()

        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned,
            flags=re.IGNORECASE
        )

        cleaned = re.sub(
            r"\s*```$",
            "",
            cleaned
        )

        data = json.loads(cleaned)

        answer = data.get("answer")

        chunk_ids = data.get("source_chunk_ids")

        if not isinstance(answer, str):
            raise ValueError("Answer must be a string.")

        if not isinstance(chunk_ids, list):
            raise ValueError("Source chunk IDs must be a list.")

        # Reject invalid chunk IDs

        if not all(
            isinstance(chunk_id, int)
            and not isinstance(chunk_id, bool)
            for chunk_id in chunk_ids
        ):
            raise ValueError("Invalid source chunk ID.")

        return normalize_answer(answer), chunk_ids

    except (json.JSONDecodeError, ValueError, AttributeError) as error:

        logger.warning(
            "Unable to parse Gemini JSON response: %s",
            error
        )

        raise ValueError(
            "Gemini returned an invalid structured response."
        )


# ==========================================
# 12. Validate cited chunk IDs
# ==========================================

def validate_chunk_ids(chunk_ids, chunk_map):

    valid_ids = []

    for chunk_id in chunk_ids:

        if chunk_id in chunk_map and chunk_id not in valid_ids:
            valid_ids.append(chunk_id)

        else:
            logger.warning(
                "Invalid or duplicate chunk ID: %s",
                chunk_id
            )

            return []

    return valid_ids


# ==========================================
# 13. Verify answer against cited evidence
# ==========================================

def verify_answer(answer, chunk_ids, chunk_map):

    if not chunk_ids:
        return False

    cited_context = []

    for chunk_id in chunk_ids:

        chunk = chunk_map[chunk_id]

        cited_context.append(
            f"[Source page: {chunk['page']}]\n"
            f"{chunk['content']}"
        )

    context = "\n\n".join(cited_context)

    verification = verification_prompt.format(
        answer=answer,
        context=context
    )

    response = llm.invoke(verification)

    verdict = normalize_answer(
        extract_answer(response)
    ).upper()

    logger.info(
        "Citation verification result: %s",
        verdict
    )

    return verdict == "SUPPORTED"


# ==========================================
# 14. Convert chunk IDs into page citations
# ==========================================

def get_source_pages(chunk_ids, chunk_map):

    pages = set()

    for chunk_id in chunk_ids:

        page = chunk_map[chunk_id]["page"]

        if page != "Unknown":
            pages.add(page)

    return [
        f"Page {page}"
        for page in sorted(
            pages,
            key=lambda value: (
                not value.isdigit(),
                int(value) if value.isdigit() else value
            )
        )
    ]


# ==========================================
# 15. Ask a question about a document
# ==========================================

def ask_question(question: str, document_id: str = None):

    try:

        # Retrieve relevant document chunks

        results = hybrid_rerank_search(
            question,
            retrieve_k=20,
            top_n=5,
            document_id=document_id
        )

        if not results:

            return {
                "question": question,
                "answer": UNSUPPORTED_MESSAGE,
                "sources": []
            }

        # Prepare context and chunk mapping

        context, chunk_map = prepare_context(results)

        formatted_prompt = prompt.format(
            context=context,
            question=question
        )

        # Generate structured answer

        response = llm.invoke(formatted_prompt)

        raw_answer = extract_answer(response)

        answer, chunk_ids = parse_generated_response(
            raw_answer
        )

        # Handle unsupported answer

        if is_unsupported_answer(answer):

            return {
                "question": question,
                "answer": UNSUPPORTED_MESSAGE,
                "sources": []
            }

        # Validate chunk IDs

        valid_chunk_ids = validate_chunk_ids(
            chunk_ids,
            chunk_map
        )

        if not valid_chunk_ids:

            logger.warning(
                "No valid supporting chunks were returned."
            )

            return {
                "question": question,
                "answer": UNSUPPORTED_MESSAGE,
                "sources": []
            }

        # Verify answer against cited evidence

        is_supported = verify_answer(
            answer,
            valid_chunk_ids,
            chunk_map
        )

        if not is_supported:

            logger.warning(
                "Answer failed citation verification."
            )

            return {
                "question": question,
                "answer": UNSUPPORTED_MESSAGE,
                "sources": []
            }

        # Generate page citations from verified chunks

        sources = get_source_pages(
            valid_chunk_ids,
            chunk_map
        )

        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }

    except Exception:

        logger.exception(
            "Error while generating document answer"
        )

        raise RuntimeError(
            "Unable to generate an answer. Please try again later."
        )


# ==========================================
# 16. Stream an answer about a document
# ==========================================

def stream_question(question: str, document_id: str = None):

    try:

        results = hybrid_rerank_search(
            question,
            retrieve_k=20,
            top_n=5,
            document_id=document_id
        )

        if not results:

            yield UNSUPPORTED_MESSAGE
            return

        context, _ = prepare_context(results)

        formatted_prompt = streaming_prompt.format(
            context=context,
            question=question
        )

        for chunk in llm.stream(formatted_prompt):

            if isinstance(chunk.content, str):

                yield chunk.content

            elif isinstance(chunk.content, list):

                for block in chunk.content:

                    if (
                        isinstance(block, dict)
                        and block.get("type") == "text"
                    ):

                        yield block["text"]

    except Exception:

        logger.exception(
            "Error while streaming document answer"
        )

        raise RuntimeError(
            "Unable to stream the answer. Please try again later."
        )
