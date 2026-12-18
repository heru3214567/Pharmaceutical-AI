def chunk_documents(documents, chunk_size=500, overlap=100):
    """
    Divide extracted document text into smaller chunks.
    Preserve page numbers and source information.
    """

    chunks = []

    for document in documents:
        text = document["content"]
        page = document["page"]

        start = 0

        while start < len(text):
            end = start + chunk_size

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "content": chunk_text,
                    "page": page
                })

            start += chunk_size - overlap

    return chunks