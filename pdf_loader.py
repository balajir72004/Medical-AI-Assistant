from pypdf import PdfReader

def extract_text(pdf_path):

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text = text + page_text + "\n"

    return text


# Test the function

pdf_path = "documents/Medical Guidelines.pdf"

text = extract_text(pdf_path)

print(text)