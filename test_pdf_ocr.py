
import pymupdf
import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

pdf_path = r"C:\Users\Anish\Downloads\AnishUttekarResume (1).pdf"

document = pymupdf.open(pdf_path)

print("Total pages:", len(document))

for page_number, page in enumerate(document, start=1):

    # First, try normal text extraction
    extracted_text = page.get_text("text").strip()

    # If insufficient text exists, use OCR
    if len(extracted_text) < 50:
        print(f"\nPage {page_number}: Using OCR")

        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))
        image = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        extracted_text = pytesseract.image_to_string(image)

    else:
        print(f"\nPage {page_number}: Using normal extraction")

    print(f"\n========== PAGE {page_number} ==========")
    print(extracted_text)

document.close()
