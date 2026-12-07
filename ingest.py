
from pathlib import Path
from pypdf import PdfReader


def chunks(text, size=160, overlap=32):
    words = text.split()
    step = size - overlap

    for start in range(0, len(words), step):
        passage = words[start:start + size]
        yield " ".join(passage)

        if start + size >= len(words):
            break


def ingest_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    filename = Path(pdf_path).name

    rows = []

    for page_number, page in enumerate(reader.pages, 1):
        for passage in chunks(page.extract_text() or ""):
            rows.append(
                (filename, page_number, passage)
            )

    return rows
