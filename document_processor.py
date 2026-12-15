
import pymupdf
import pytesseract

from PIL import Image
from langchain_core.documents import Document


# Tesseract installation path
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def process_pdf(pdf_path):
    documents = []

    pdf = pymupdf.open(pdf_path)

    for page_number, page in enumerate(pdf, start=1):

        # 1. Extract normal PDF text
        text = page.get_text("text").strip()

        extraction_method = "text"

        # 2. Use OCR if insufficient text is available
        if len(text) < 50:

            print(f"Page {page_number}: Running OCR")

            pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))

            image = Image.frombytes(
                "RGB",
                [pix.width, pix.height],
                pix.samples
            )

            text = pytesseract.image_to_string(image).strip()

            extraction_method = "ocr"

        # 3. Detect tables
        table_content = []

        tables = page.find_tables()

        for table in tables.tables:
            extracted_table = table.extract()

            for row in extracted_table:
                table_content.append(" | ".join(
                    str(cell) if cell is not None else ""
                    for cell in row
                ))

        # 4. Add table content to extracted text
        if table_content:
            text += "\n\nTABLE DATA:\n" + "\n".join(table_content)

        # 5. Create LangChain Document
        if text:
            document = Document(
                page_content=text,
                metadata={
                    "source": pdf_path,
                    "page": page_number,
                    "page_label": str(page_number),
                    "extraction_method": extraction_method,
                    "has_tables": bool(table_content)
                }
            )

            documents.append(document)

        print(
            f"Page {page_number}: "
            f"{extraction_method} extraction completed"
        )

    pdf.close()

    return documents
