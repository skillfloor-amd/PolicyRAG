import re
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from scripts.config import CHUNK_SIZE, CHUNK_OVERLAP


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, 
                                                separators=["\n\n", "\n", ". ", " ", ""], add_start_index=True)

    chunks = []

    for doc in documents:
        sections = re.split( r"(?m)(?=^#{1,3}\s+)", doc.page_content )

        for section in sections:
            section = section.strip()

            if not section:
                continue

            lines = section.splitlines()
            heading = ""
            content = section

            if lines[0].startswith("#"):
                heading = lines[0].lstrip("#").strip()
                content = "\n".join(lines[1:]).strip()

            if not content:
                continue

            section_chunks = splitter.split_text(content)

            for index, text in enumerate(section_chunks):
                metadata = doc.metadata.copy()
                metadata["section"] = heading or metadata.get("section", "")

                chunks.append(Document(page_content=f"{heading}\n{text}" if heading else text, metadata=metadata))

    return chunks