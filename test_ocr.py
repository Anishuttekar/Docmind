
import pytesseract
from PIL import Image, ImageDraw

# 1. Set the Tesseract executable path
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# 2. Create a test image
image = Image.new("RGB", (600, 150), color="white")

draw = ImageDraw.Draw(image)

draw.text(
    (20, 50),
    "DocuMind OCR Testing 12345",
    fill="black"
)

# 3. Extract text using OCR
extracted_text = pytesseract.image_to_string(image)

# 4. Display extracted text
print("\n========== OCR RESULT ==========")
print(extracted_text)
print("================================")
