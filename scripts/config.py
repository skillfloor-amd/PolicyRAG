import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:4b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "embeddinggemma")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

COLLECTION_NAME = os.getenv("COLLECTION_NAME", "policyrag")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "3"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))
RETRIEVAL_METHOD = os.getenv("RETRIEVAL_METHOD", "similarity").lower()

MMR_FETCH_K = int(os.getenv("MMR_FETCH_K", "10"))
MMR_LAMBDA = float(os.getenv("MMR_LAMBDA", "0.7"))

MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "6"))
MIN_ANSWER_SENTENCES = int(os.getenv("MIN_ANSWER_SENTENCES", "3"))
MAX_ANSWER_SENTENCES = int(os.getenv("MAX_ANSWER_SENTENCES", "3"))

TEMPERATURE = float(os.getenv("TEMPERATURE", "0.3"))
NUM_CTX = int(os.getenv("NUM_CTX", "4096"))
NUM_PREDICT = int(os.getenv("NUM_PREDICT", "256"))

UNAVAILABLE_MESSAGE = "This information is not available in the provided policy documents."
INTENT_PROMPT = os.getenv("INTENT_PROMPT", "")
GENERAL_PROMPT = os.getenv("GENERAL_PROMPT", "")
REWRITE_PROMPT = os.getenv("REWRITE_PROMPT", "")
SYSTEM_PROMPT = os.getenv("SYSTEM_PROMPT", "")
