
from scripts.graph import run_rag


def main():
    history = []

    while True:
        try:
            question = input("You: ").strip()

            if question.lower() in {"exit", "quit"}:
                break
            if not question:
                continue

            result = run_rag(question, history)
            history = result.get("chat_history", history)

            print(f"\nAssistant: {result.get('answer', '').strip()}\n")

        except (KeyboardInterrupt, EOFError):
            break
        except Exception as e:
            print(f"\nError: {type(e).__name__}: {e}\n")

    print("\nConversation ended.")


if __name__ == "__main__":
    main()
