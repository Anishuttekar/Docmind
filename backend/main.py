
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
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
# 2. Create upload directory
# ==========================================

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE = 10 * 1024 * 1024


# ==========================================
# 3. Load environment variables
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")


# ==========================================
# 4. Initialize Gemini embeddings
# ==========================================

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=api_key
)


# ==========================================
# 5. Initialize ChromaDB
# ==========================================

vectorstore = Chroma(
    collection_name="documind_resume",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


# ==========================================
# 6. Initialize text splitter
# ==========================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)


# ==========================================
# 7. Question request model
# ==========================================

class QuestionRequest(BaseModel):
    question: str
    document_id: str | None = None


# ==========================================
# 8. Home endpoint
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Welcome to DocuMind API!",
        "status": "running"
    }


# ==========================================
# 9. Health check endpoint
# ==========================================

@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# ==========================================
# 10. List uploaded documents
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
# 11. Delete document endpoint
# ==========================================

@app.delete("/documents/{document_id}")
def delete_document(document_id: str):

    # Find chunks belonging to this document
    existing_documents = vectorstore.get(
        where={"file_hash": document_id},
        include=["metadatas"]
    )

    chunk_ids = existing_documents["ids"]
    metadatas = existing_documents["metadatas"]

    # Check whether document exists
    if not chunk_ids:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    # Get the original filename
    filename = metadatas[0].get("filename")

    # Delete only the selected document's chunks
    vectorstore.delete(ids=chunk_ids)

    # Locate and delete the uploaded PDF
    deleted_file = False

    if filename:
        file_path = UPLOAD_DIR / Path(filename).name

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
# 12. PDF upload endpoint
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

    # Calculate SHA-256 document ID
    file_hash = hashlib.sha256(content).hexdigest()

    # Check duplicate document
    existing_documents = vectorstore.get(
        where={"file_hash": file_hash},
        include=["metadatas"]
    )

    if existing_documents["ids"]:
        raise HTTPException(
            status_code=409,
            detail="This PDF has already been uploaded."
        )

    # Use a unique filename based on document ID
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

        # Split into chunks
        chunks = text_splitter.split_documents(documents)

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No text chunks generated from PDF"
            )

        # Add metadata
        for chunk in chunks:
            chunk.metadata["file_hash"] = file_hash
            chunk.metadata["filename"] = file.filename

        # Store in ChromaDB
        vectorstore.add_documents(chunks)

    except Exception:
        if file_path.exists():
            file_path.unlink()
        raise

    return {
        "message": "PDF processed and stored successfully!",
        "filename": file.filename,
        "document_id": file_hash,
        "total_pages": len(documents),
        "total_chunks": len(chunks)
    }


# ==========================================
# 13. Question-answering endpoint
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

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing question: {str(e)}"
        )


# ==========================================
# 14. Streaming question-answering endpoint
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

        except Exception as e:

            error_data = json.dumps({
                "type": "error",
                "message": str(e)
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
