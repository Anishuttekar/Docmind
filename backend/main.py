
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
from pathlib import Path
from pydantic import BaseModel
import os
import json
import hashlib

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

from document_processor import process_pdf
from rag_service import ask_question, stream_question


# ==========================================
# 1. Initialize FastAPI
# ==========================================

app = FastAPI(
    title="DocuMind API",
    description="Production RAG Pipeline API",
    version="1.0.0"
)


# ==========================================
# 2. Global Exception Handler
# ==========================================

@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    exc: Exception
):
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "message": "An unexpected internal server error occurred.",
            "error": "Internal Server Error"
        }
    )


# ==========================================
# 3. Create upload directory
# ==========================================

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE = 10 * 1024 * 1024


# ==========================================
# 4. Load environment variables
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")


# ==========================================
# 5. Initialize Gemini embeddings
# ==========================================

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=api_key
)


# ==========================================
# 6. Initialize ChromaDB
# ==========================================

vectorstore = Chroma(
    collection_name="documind_resume",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


# ==========================================
# 7. Initialize text splitter
# ==========================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)


# ==========================================
# 8. Question request model
# ==========================================

class QuestionRequest(BaseModel):
    question: str
    document_id: str | None = None


# ==========================================
# 9. Home endpoint
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Welcome to DocuMind API!",
        "status": "running"
    }


# ==========================================
# 10. Health check endpoint
# ==========================================

@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# ==========================================
# 11. List uploaded documents
# ==========================================

@app.get("/documents")
def list_documents():

    data = vectorstore.get(
        include=["metadatas"]
    )

    metadatas = data["metadatas"]

    documents = {}

    for metadata in metadatas:

        document_id = metadata.get("file_hash")

        if not document_id:
            continue

        if document_id not in documents:

            source = metadata.get("source", "")

            filename = metadata.get(
                "filename",
                Path(source).name
            )

            documents[document_id] = {
                "filename": filename,
                "document_id": document_id,
                "total_chunks": 0
            }

        documents[document_id]["total_chunks"] += 1

    return {
        "documents": list(documents.values())
    }


# ==========================================
# 12. Delete document endpoint
# ==========================================

@app.delete("/documents/{document_id}")
def delete_document(document_id: str):

    existing_documents = vectorstore.get(
        where={"file_hash": document_id},
        include=["metadatas"]
    )

    chunk_ids = existing_documents["ids"]
    metadatas = existing_documents["metadatas"]

    if not chunk_ids:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    # Get actual stored filename
    stored_filename = metadatas[0].get("stored_filename")

    # Backward compatibility for older documents
    if not stored_filename:
        stored_filename = metadatas[0].get("filename")

    # Delete chunks from ChromaDB
    vectorstore.delete(ids=chunk_ids)

    # Delete physical PDF file
    deleted_file = False

    if stored_filename:

        safe_name = Path(stored_filename).name
        file_path = UPLOAD_DIR / safe_name

        if file_path.exists():
            file_path.unlink()
            deleted_file = True

    return {
        "message": "Document deleted successfully",
        "document_id": document_id,
        "deleted_chunks": len(chunk_ids),
        "file_deleted": deleted_file
    }


# ==========================================
# 13. PDF upload endpoint
# ==========================================

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    # Validate filename
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    # Read uploaded file
    content = await file.read()

    # Validate file size
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit."
        )

    # Validate empty file
    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    # Validate PDF signature
    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file. Please upload a valid PDF."
        )

    # Generate SHA-256 document ID
    file_hash = hashlib.sha256(content).hexdigest()

    # Check duplicate uploads
    existing_documents = vectorstore.get(
        where={"file_hash": file_hash},
        include=["metadatas"]
    )

    if existing_documents["ids"]:
        raise HTTPException(
            status_code=409,
            detail="This PDF has already been uploaded."
        )

    # Save PDF using hash-based filename
    safe_filename = f"{file_hash}.pdf"
    file_path = UPLOAD_DIR / safe_filename

    file_path.write_bytes(content)

    try:

        # Extract PDF content
        documents = process_pdf(str(file_path))

        if not documents:
            raise HTTPException(
                status_code=400,
                detail="No readable content found in PDF"
            )

        # Split documents into chunks
        chunks = text_splitter.split_documents(documents)

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No text chunks generated from PDF"
            )

        # Attach metadata to every chunk
        for chunk in chunks:

            chunk.metadata["file_hash"] = file_hash
            chunk.metadata["filename"] = file.filename
            chunk.metadata["stored_filename"] = safe_filename

        # Generate unique, predictable chunk IDs
        chunk_ids = [
            f"{file_hash}_{index}"
            for index in range(len(chunks))
        ]

        # Insert chunks into ChromaDB
        vectorstore.add_documents(
            documents=chunks,
            ids=chunk_ids
        )

    except Exception:

        # ======================================
        # ROLLBACK: Remove partially stored data
        # ======================================

        try:

            vectorstore.delete(
                where={"file_hash": file_hash}
            )

            print("ChromaDB rollback completed.")

        except Exception as cleanup_error:

            print(
                "ChromaDB rollback failed:",
                cleanup_error
            )

        # ======================================
        # Remove uploaded PDF
        # ======================================

        try:

            if file_path.exists():
                file_path.unlink()

        except OSError as cleanup_error:

            print(
                "PDF cleanup failed:",
                cleanup_error
            )

        # Preserve original exception
        raise

    # Successful upload response
    return {
        "message": "PDF processed and stored successfully!",
        "filename": file.filename,
        "document_id": file_hash,
        "total_pages": len(documents),
        "total_chunks": len(chunks)
    }


# ==========================================
# 14. Question-answering endpoint
# ==========================================

@app.post("/ask")
def ask_document(request: QuestionRequest):

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:

        result = ask_question(
            request.question,
            document_id=request.document_id
        )

        return result

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Error processing question. Please try again later."
        )


# ==========================================
# 15. Streaming question-answering endpoint
# ==========================================

@app.post("/ask/stream")
def ask_document_stream(request: QuestionRequest):

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    def generate_stream():

        try:

            for chunk in stream_question(
                request.question,
                document_id=request.document_id
            ):

                event_data = json.dumps({
                    "type": "token",
                    "content": chunk
                })

                yield f"data: {event_data}\n\n"

            yield 'data: {"type": "done"}\n\n'

        except Exception:

            error_data = json.dumps({
                "type": "error",
                "message": "An error occurred while generating the response."
            })

            yield f"data: {error_data}\n\n"

    return StreamingResponse(
        generate_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )
