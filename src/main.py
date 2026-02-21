"""
CLI entry point for the company knowledge base agent.

Usage:
    python -m src.main
    python -m src.main --kb path/to/knowledge_base.json
    python -m src.main --kb knowledge_base.json --thread my-session-id

At the prompt, type your question and press Enter.
Type 'exit' or 'quit' (or press Ctrl+C) to end the session.

The agent maintains full conversation history within a session via the
thread_id. Reusing the same --thread value across runs lets you continue
a previous conversation (as long as the process hasn't been restarted,
since history is stored in memory).
"""

import argparse
import sys
import uuid

from src.ai.index import AgentResponse, create_kb_agent, run_agent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Company Knowledge Base Agent — ask questions answered from internal docs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m src.main\n"
            "  python -m src.main --kb ./knowledge_base.json\n"
            "  python -m src.main --kb ./knowledge_base.json --thread session-42\n"
        ),
    )
    parser.add_argument(
        "--kb",
        type=str,
        default="knowledge_base.json",
        metavar="PATH",
        help="Path to the knowledge base JSON file (default: knowledge_base.json)",
    )
    parser.add_argument(
        "--thread",
        type=str,
        default=None,
        metavar="ID",
        help=(
            "Conversation thread ID. Defaults to a new UUID each run. "
            "Pass the same value to resume a previous session."
        ),
    )
    return parser.parse_args()


def print_response(response: AgentResponse) -> None:
    """
    Pretty-print the structured agent response to stdout.

    Keeping display logic separate from agent logic makes it easy to swap
    in a different output format (JSON, HTML, etc.) without touching the agent.
    """
    print()
    print(f"Agent: {response.answer}")

    if response.sources:
        print(f"Sources: {response.sources}")

    if response.needs_escalation:
        print("Note: This may need human follow-up.")

    print()


def main() -> None:
    args = parse_args()

    # Auto-generate a thread_id if the user didn't supply one.
    # A UUID guarantees a fresh conversation history each run by default.
    thread_id = args.thread or str(uuid.uuid4())

    print(f"Knowledge base: {args.kb}")
    print(f"Session ID:     {thread_id}")
    print("Type your question and press Enter. Type 'exit' or 'quit' to stop.\n")

    # Build the agent. Errors here (missing file, missing env vars) are fatal —
    # we print a clean message and exit rather than showing a raw traceback.
    try:
        agent = create_kb_agent(kb_path=args.kb)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except EnvironmentError as e:
        print(f"Configuration error: {e}", file=sys.stderr)
        sys.exit(1)

    # Interactive conversation loop — keeps running until the user quits.
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            # Ctrl+C or piped input exhausted — exit cleanly
            print("\nExiting.")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        # Surface agent errors as readable messages rather than tracebacks.
        # In production you'd want to log the full exception here too.
        try:
            response = run_agent(agent, message=user_input, thread_id=thread_id)
            print_response(response)
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
