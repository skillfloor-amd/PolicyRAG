from typing import TypedDict, Required
from langchain_core.documents import Document

class PolicyRAGState(TypedDict):
    question: Required[str]
    intent: Required[str]
    standalone_question: Required[str]
    chat_history: Required[list[dict[str, str]]]
    documents: Required[list[Document]]
    context: Required[str]
    answer: Required[str]
    sources: Required[list[str]]
