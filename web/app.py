import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from scripts.graph import run_rag
from scripts.config import LLM_MODEL, EMBEDDING_MODEL

app = Flask(__name__, template_folder="templates", static_folder="static")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    question = data.get("message", "").strip()
    history = data.get("history", [])

    if not question:
        return jsonify({"error": "Message cannot be empty."}), 400

    if not isinstance(history, list):
        return jsonify({"error": "Invalid conversation history."}), 400

    try:
        result = run_rag(question, history)

        return jsonify({
            "answer": result.get("answer", ""),
            "sources": result.get("sources", [])
        })

    except Exception:
        app.logger.exception("RAG request failed")
        return jsonify({
            "error": "Unable to process your request. Check that Ollama is running."
        }), 500


@app.route("/api/settings")
def settings():
    return jsonify({
        "llm_model": LLM_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "storage": "Local ChromaDB",
        "history_storage": "Browser local storage"
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)