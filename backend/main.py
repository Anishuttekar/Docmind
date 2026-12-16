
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

# Maximum PDF upload size: 10 MB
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

    # Retrieve all document metadata from ChromaDB
    data = vectorstore.get(
        include=["metadatas"]
    )

    metadatas = data["metadatas"]

    # Group chunks by document ID
    documents = {}

    for metadata in metadatas:

        document_id = metadata.get("file_hash")

        # Skip old chunks without a document ID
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
# 10. PDF upload endpoint
# ==========================================

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    # Validate PDF filename
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    file_path = UPLOAD_DIR / Path(file.filename).name

    content = await file.read()

    # Check uploaded file size
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit."
        )

    # Check empty file
    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    # Check actual PDF file signature
    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file. Please upload a valid PDF."
        )

    # Calculate SHA-256 hash of uploaded PDF
    file_hash = hashlib.sha256(content).hexdigest()

    # Check whether this PDF already exists in ChromaDB
    existing_documents = vectorstore.get(
        where={"file_hash": file_hash},
        include=["metadatas"],
    )

    if existing_documents["ids"]:
        raise HTTPException(
            status_code=409,
            detail="This PDF has already been uploaded."
        )

    file_path.write_bytes(content)

    # Extract text using document processor
    documents = process_pdf(str(file_path))

    if not documents:
        raise HTTPException(
            status_code=400,
            detail="No readable content found in PDF"
        )

    # Split extracted text into chunks
    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="No text chunks generated from PDF"
        )

    # Add metadata to every chunk
    for chunk in chunks:
        chunk.metadata["file_hash"] = file_hash
        chunk.metadata["filename"] = file_path.name

    # Store chunks in ChromaDB
    vectorstore.add_documents(chunks)

    return {
        "message": "PDF processed and stored successfully!",
        "filename": file_path.name,
        "document_id": file_hash,
        "total_pages": len(documents),
        "total_chunks": len(chunks)
    }


# ==========================================
# 11. Question-answering endpoint
# ==========================================

@app.post("/ask")
def ask_document(request: QuestionRequest):

    # Validate question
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
# 12. Streaming question-answering endpoint
# ==========================================

@app.post("/ask/stream")
def ask_document_stream(request: QuestionRequest):

    # Validate question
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

                # Send each generated chunk as an SSE event
                event_data = json.dumps({
                    "type": "token",
                    "content": chunk
                })

                yield f"data: {event_data}\n\n"

            # Signal that streaming is complete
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
