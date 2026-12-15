from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load the PDF
file_path = r"C:\Users\Anish\Downloads\AnishUttekarResume (1).pdf"

loader = PyPDFLoader(file_path)
documents = loader.load()

# 2. Initialize the text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

# 3. Split the documents
chunks = text_splitter.split_documents(documents)

# 4. Display results
print("Total pages:", len(documents))
print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks, start=1):
    print(f"\nChunk {i}:")
    print(chunk.page_content)
    print("Metadata:", chunk.metadata)