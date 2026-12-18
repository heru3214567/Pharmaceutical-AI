from pypdf import PdfReader


def load_pdf(file_path):
    """Extract text from every page of a PDF."""

    reader = PdfReader(file_path)

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text and text.strip():
            documents.append({
                "page": page_number,
                "content": text
            })

    return documents