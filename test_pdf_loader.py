from langchain_community.document_loaders import PyPDFLoader

# Path to your PDF file
file_path = r"C:\Users\Anish\Downloads\AnishUttekarResume (1).pdf"

# Load the PDF
loader = PyPDFLoader(file_path)

documents = loader.load()

# Display extracted content
print("Total pages:", len(documents))

for i, doc in enumerate(documents, start=1):
    print(f"\nPage {i}:")
    print(doc.page_content[:500])