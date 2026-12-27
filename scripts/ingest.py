from hashlib import sha256
from pathlib import Path

from docx import Document as WordDocument
from pypdf import PdfReader
from langchain_core.documents import Document

from scripts.config import DATA_DIR
from scripts.chunking import split_documents
from scripts.retriever import get_vector_store


def load_documents() -> list[Document]:
    documents = []

    for path in sorted(DATA_DIR.rglob("*")):
        if not path.is_file():
            continue

        source = Path(str(path)).relative_to(DATA_DIR).as_posix()
        extension = path.suffix.lower()

        if extension == ".pdf":
            for page_number, page in enumerate(PdfReader(path).pages, 1):
                content = page.extract_text() or ""

                if content.strip():
                    documents.append(Document(page_content=content, metadata={"source": source, "page": page_number, "file_type": extension}))

        elif extension == ".docx":
            doc = WordDocument(path)
            content = []

            for paragraph in doc.paragraphs:
                text = paragraph.text.strip()

                if not text:
                    continue

                if paragraph.style.name.startswith("Heading"):
                    content.append(f"## {text}")
                else:
                    content.append(text)

            for table in doc.tables:
                for row in table.rows:
                    content.append(" | ".join(cell.text.strip() for cell in row.cells))

            text = "\n\n".join(content)

            if text.strip():
                documents.append(Document(page_content=text, metadata={"source": source, "file_type": extension }))

        elif extension in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore")

            if text.strip():
                documents.append(Document(page_content=text, metadata={"source": source, "file_type": extension}))


    return documents


def ingest_documents() -> int:
    documents = load_documents()

    if not documents:
        return 0

    chunks = split_documents(documents)

    ids = [
        sha256(f"{doc.metadata['source']}:{doc.metadata.get('page', 0)}:{doc.metadata.get('section', '')}:{index}:{doc.page_content}".encode("utf-8")).hexdigest()
        for index, doc in enumerate(chunks)
    ]

    get_vector_store().add_documents(chunks, ids=ids)

    return len(chunks)

if __name__ == "__main__":
    ingest_documents()