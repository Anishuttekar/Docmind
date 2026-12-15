
from document_processor import process_pdf

pdf_path = r"C:\Users\Anish\Downloads\AnishUttekarResume (1).pdf"

documents = process_pdf(pdf_path)

print("\n========== PROCESSING RESULTS ==========")
print("Total documents:", len(documents))

for doc in documents:
    print("\nPage:", doc.metadata["page_label"])
    print("Method:", doc.metadata["extraction_method"])
    print("Has tables:", doc.metadata["has_tables"])
    print("Content preview:", doc.page_content[:200])

print("========================================")
