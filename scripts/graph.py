
from langgraph.graph import StateGraph, START, END
from langchain_core.runnables import RunnableLambda

from scripts.state import PolicyRAGState
from scripts.config import MAX_HISTORY_MESSAGES
from scripts.retriever import get_retriever
from scripts.generator import classify_chain, general_chain, rewrite_chain, answer_chain


def route_intent(state: PolicyRAGState):
    return state["intent"]


def retrieve(state: PolicyRAGState):
    documents = get_retriever().invoke(state["standalone_question"])
    context = "\n\n".join(doc.page_content for doc in documents)
    sources = list(dict.fromkeys(doc.metadata.get("source", "Unknown") for doc in documents))

    return {"documents": documents, "context": context, "sources": sources}


def update_history(state: PolicyRAGState):
    history = state.get("chat_history", [])
    updated = history + [{"role": "user", "content": state["question"]}, {"role": "assistant", "content": state["answer"]}]

    return {"chat_history": updated[-MAX_HISTORY_MESSAGES:]}


builder = StateGraph(PolicyRAGState)

builder.add_node("classify", classify_chain)
builder.add_node("general", general_chain)
builder.add_node("rewrite", rewrite_chain)
builder.add_node("retrieve", RunnableLambda(retrieve))
builder.add_node("generate", answer_chain)
builder.add_node("update_history", update_history)

builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", route_intent, {
    "general": "general",
    "policy": "rewrite"
})
builder.add_edge("general", "update_history")
builder.add_edge("rewrite", "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", "update_history")
builder.add_edge("update_history", END)

rag_graph = builder.compile()


def run_rag(question: str, chat_history: list[dict[str, str]] | None = None):
    question = question.strip()

    if not question:
        return {"answer": "", "chat_history": chat_history or [], "documents": [], "context": "", "sources": []}

    return rag_graph.invoke({"question": question, "chat_history": chat_history or []})
