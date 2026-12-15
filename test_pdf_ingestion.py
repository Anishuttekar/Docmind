
import os
from dotenv import load_dotenv

from document_processor import process_pdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

# 1. Process PDF using DocuMind's document processor
file_path = r"C:\Users\Anish\Downloads\AnishUttekarResume (1).pdf"

documents = process_pdf(file_path)

print("\nPDF processed successfully!")
print("Total pages:", len(documents))

# 2. Split PDF into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

chunks = text_splitter.split_documents(documents)

print("Total chunks:", len(chunks))

# 3. Initialize Gemini embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# 4. Create a fresh ChromaDB collection
vectorstore = Chroma(
    collection_name="documind_resume",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# Remove previously stored chunks
vectorstore.delete_collection()

# Recreate collection and store new chunks
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db",
    collection_name="documind_resume"
)


print("\nResume stored in ChromaDB successfully!")

# 5. Search the stored resume
query = "What technologies were used in the Raseed project?"

results = vectorstore.similarity_search(query, k=2)

print("\nSearch results:")

for result in results:
    print("\nContent:", result.page_content)
    print("Page:", result.metadata.get("page_label"))
