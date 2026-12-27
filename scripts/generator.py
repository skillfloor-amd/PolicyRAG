
import json
import re

from ollama import Client
from langchain_core.runnables import RunnableLambda

from scripts.config import (
    LLM_MODEL, OLLAMA_BASE_URL, TEMPERATURE, NUM_CTX, NUM_PREDICT,
    MAX_HISTORY_MESSAGES, UNAVAILABLE_MESSAGE, INTENT_PROMPT,
    GENERAL_PROMPT, REWRITE_PROMPT, SYSTEM_PROMPT
)

client = Client(host=OLLAMA_BASE_URL)


def format_history(history):
    return "\n".join(
        f"{item['role']}: {item['content']}"
        for item in (history or [])[-MAX_HISTORY_MESSAGES:]
        if item.get("role") and item.get("content")
    )


def get_response(messages, max_tokens=None, output_format=None):
    kwargs = {
        "model": LLM_MODEL, "messages": messages,
        "options": {"temperature": TEMPERATURE, "num_ctx": NUM_CTX, "num_predict": max_tokens or NUM_PREDICT}
    }

    if output_format:
        kwargs["format"] = output_format

    response = client.chat(**kwargs, think=False)
    content = response.message.content or ""

    if response.done_reason == "length":
        raise RuntimeError("Language model response was truncated.")
    if not content.strip():
        raise RuntimeError("Language model returned an empty response.")

    return content.strip()


def generate(prompt, question, history, max_tokens=None):
    return get_response([
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"Conversation history:\n{format_history(history)}\n\nUser message:\n{question}"}
    ], max_tokens=max_tokens)


def classify_intent(question, history):
    result = get_response([
        {"role": "system", "content": INTENT_PROMPT},
        {"role": "user", "content": f"Conversation history:\n{format_history(history)}\n\nLatest message:\n{question}"}
    ], max_tokens=64, output_format="json")

    try:
        intent = json.loads(result).get("intent", "").lower().strip()
    except (json.JSONDecodeError, AttributeError):
        match = re.search(r"\b(general|policy)\b", result.lower())
        intent = match.group(1) if match else ""

    return intent if intent in {"general", "policy"} else "policy"


def rewrite_question(question, history):
    if not history:
        return question

    return generate(REWRITE_PROMPT, question, history).strip('"') or question


def generate_general_answer(question, history):
    return generate(GENERAL_PROMPT, question, history, max_tokens=512)


def generate_answer(question, context, history):
    if not context or not context.strip():
        return UNAVAILABLE_MESSAGE

    return get_response([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Conversation history:\n{format_history(history)}\n\nPolicy context:\n{context}\n\nQuestion:\n{question}"}
    ])


classify_chain = RunnableLambda(
    lambda s: {"intent": classify_intent(s["question"], s.get("chat_history", []))}
)

general_chain = RunnableLambda(
    lambda s: {
        "answer": generate_general_answer(s["question"], s.get("chat_history", [])),
        "standalone_question": "", "documents": [], "context": "", "sources": []
    }
)

rewrite_chain = RunnableLambda(
    lambda s: {"standalone_question": rewrite_question(s["question"], s.get("chat_history", []))}
)

answer_chain = RunnableLambda(
    lambda s: {"answer": generate_answer(s["standalone_question"], s.get("context", ""), s.get("chat_history", []))}
)
