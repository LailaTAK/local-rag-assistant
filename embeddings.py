
from pathlib import Path
from uuid import uuid4

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


MODEL = "qwen3-embedding:0.6b"


def get_collection(collection):
    return Chroma(
        collection_name=collection,
        persist_directory=str(Path("chroma")),
        embedding_function=OllamaEmbeddings(model=MODEL)
    )


def create_documents(rows):
    documents = []

    for source_id, (filename, page, passage) in enumerate(rows, 1):
        document = Document(
            page_content=passage,
            metadata={
                "filename": filename,
                "page": page,
                "source_id": source_id
            }
        )

        documents.append(document)

    return documents


def index_documents(rows):
    collection = f"pdf_{uuid4().hex}"

    documents = create_documents(rows)

    db = get_collection(collection)

    db.add_documents(
        documents,
        ids=[str(doc.metadata["source_id"]) for doc in documents]
    )

    return collection
