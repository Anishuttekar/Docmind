
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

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
# 2. Configure CORS
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# 3. Global Exception Handler
# ==========================================

@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    exc: Exception
):
    print("Unexpected error:", repr(exc))

    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "message": "An unexpected internal server error occurred.",
            "error": "Internal Server Error"
        }
    )


# ==========================================
# 4. Create upload directory
# ==========================================

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE = 10 * 1024 * 1024


# ==========================================
# 5. Load environment variables
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")


# ==========================================
# 6. Initialize Gemini embeddings
# ==========================================

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=api_key
)


# ==========================================
# 7. Initialize ChromaDB
# ==========================================

vectorstore = Chroma(
    collection_name="documind_resume",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)



# ==========================================
# Clear previous session data on startup
# ==========================================

@app.on_event("startup")
def clear_previous_session():

    print("Clearing previous document session...")

    # Delete all previously stored ChromaDB chunks
    existing_data = vectorstore.get()
    existing_ids = existing_data["ids"]

    if existing_ids:
        vectorstore.delete(ids=existing_ids)

    # Delete previously uploaded PDF files
    if UPLOAD_DIR.exists():
        for pdf_file in UPLOAD_DIR.glob("*.pdf"):
            pdf_file.unlink()

    print("Previous session cleared successfully.")

# ==========================================
# 8. Initialize text splitter
# ==========================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)


# ==========================================
# 9. Question request model
# ==========================================

class QuestionRequest(BaseModel):
    question: str
    document_id: str | None = None


# ==========================================
# 10. Home endpoint
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Welcome to DocuMind API!",
        "status": "running"
    }


# ==========================================
# 11. Health check endpoint
# ==========================================

@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# ==========================================
# 12. List uploaded documents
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
# 13. Delete document endpoint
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

    stored_filename = metadatas[0].get("stored_filename")

    if not stored_filename:
        stored_filename = metadatas[0].get("filename")

    vectorstore.delete(ids=chunk_ids)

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
# 14. PDF upload endpoint
# ==========================================

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    content = await file.read()

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit."
        )

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file. Please upload a valid PDF."
        )

    file_hash = hashlib.sha256(content).hexdigest()

    existing_documents = vectorstore.get(
        where={"file_hash": file_hash},
        include=["metadatas"]
    )

    if existing_documents["ids"]:
        raise HTTPException(
            status_code=409,
            detail="This PDF has already been uploaded."
        )

    safe_filename = f"{file_hash}.pdf"
    file_path = UPLOAD_DIR / safe_filename

    file_path.write_bytes(content)

    try:

        documents = process_pdf(str(file_path))

        if not documents:
            raise HTTPException(
                status_code=400,
                detail="No readable content found in PDF"
            )

        chunks = text_splitter.split_documents(documents)

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No text chunks generated from PDF"
            )

        for chunk in chunks:

            chunk.metadata["file_hash"] = file_hash
            chunk.metadata["filename"] = file.filename
            chunk.metadata["stored_filename"] = safe_filename

        chunk_ids = [
            f"{file_hash}_{index}"
            for index in range(len(chunks))
        ]

        vectorstore.add_documents(
            documents=chunks,
            ids=chunk_ids
        )

    except Exception:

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

        try:

            if file_path.exists():
                file_path.unlink()

        except OSError as cleanup_error:

            print(
                "PDF cleanup failed:",
                cleanup_error
            )

        raise

    return {
        "message": "PDF processed and stored successfully!",
        "filename": file.filename,
        "document_id": file_hash,
        "total_pages": len(documents),
        "total_chunks": len(chunks)
    }


# ==========================================
# 15. Question-answering endpoint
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

    except Exception as exc:

        print("Question answering error:", repr(exc))

        raise HTTPException(
            status_code=500,
            detail="Error processing question. Please try again later."
        )


# ==========================================
# 16. Streaming question-answering endpoint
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

        except Exception as exc:

            print("Streaming error:", repr(exc))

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
