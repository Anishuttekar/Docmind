
import pymupdf

pdf_path = r"C:\Users\Anish\Downloads\AnishUttekarResume (1).pdf"

document = pymupdf.open(pdf_path)

for page_number, page in enumerate(document, start=1):

    print(f"\n========== PAGE {page_number} ==========")

    tables = page.find_tables()

    if not tables.tables:
        print("No tables detected on this page.")
        continue

    for table_number, table in enumerate(tables.tables, start=1):
        print(f"\nTable {table_number}:")
        extracted_table = table.extract()

        for row in extracted_table:
            print(row)

document.close()
