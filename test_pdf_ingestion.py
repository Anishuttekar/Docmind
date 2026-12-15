import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

# 1. Load PDF
file_path = r"C:\Users\Anish\Downloads\AnishUttekarResume (1).pdf"

loader = PyPDFLoader(file_path)
documents = loader.load()

print("PDF loaded successfully!")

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

# 4. Store chunks in ChromaDB
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db",
    collection_name="documind_resume"
)

print("Resume stored in ChromaDB successfully!")

# 5. Search the stored resume
query = "What technologies were used in the Raseed project?"

results = vectorstore.similarity_search(query, k=2)

print("\nSearch results:")

for result in results:
    print("\nContent:", result.page_content)
    print("Page:", result.metadata.get("page_label"))