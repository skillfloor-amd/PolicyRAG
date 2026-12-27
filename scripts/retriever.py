
from langchain_chroma import Chroma

from scripts.config import *
from scripts.embeddings import get_embeddings


_vector_store = None
_retriever = None


def get_vector_store():
    global _vector_store

    if _vector_store is None:
        _vector_store = Chroma(collection_name=COLLECTION_NAME, embedding_function=get_embeddings(),
                               persist_directory=str(CHROMA_DIR),collection_metadata={"hnsw:space": "cosine"})

    return _vector_store


def get_retriever():
    global _retriever

    if _retriever is None:
        if RETRIEVAL_METHOD == "similarity":
            search_type = "similarity_score_threshold"
            search_kwargs = {"k": RETRIEVAL_K, "score_threshold": SIMILARITY_THRESHOLD}
        elif RETRIEVAL_METHOD == "mmr":
            search_type = "mmr"
            search_kwargs = {"k": RETRIEVAL_K, "fetch_k": MMR_FETCH_K, "lambda_mult": MMR_LAMBDA}
        else:
            raise ValueError("Invalid RETRIEVAL_METHOD.")

        _retriever = get_vector_store().as_retriever(search_type=search_type, search_kwargs=search_kwargs)

    return _retriever


def retrieve_documents(query: str):
    return get_retriever().invoke(query.strip()) if query and query.strip() else []
