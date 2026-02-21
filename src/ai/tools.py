"""
Tool definitions for the company knowledge base agent.

The knowledge base is loaded once at startup from a JSON file and captured
in a closure so the `search_knowledge_base` tool never needs to hit disk
again during a conversation. This keeps latency low and resource usage
predictable.

Expected knowledge_base.json structure:
    {
        "company": "ACME Corp",
        "description": "...",
        "entries": [
            {
                "id": "P001",
                "name": "CloudSync Pro",
                "category": "Software — Cloud Storage",
                "description": "...",
                "tags": ["cloud", "sync", ...]
            },
            ...
        ]
    }
"""

import json
from pathlib import Path

from langchain.tools import tool


def load_knowledge_base(path: str) -> dict:
    """
    Load and parse the knowledge base JSON from disk.

    Args:
        path: Relative or absolute path to the knowledge_base.json file.

    Returns:
        Parsed dictionary with at minimum a list under the key "entries".

    Raises:
        FileNotFoundError: If the file does not exist at the given path.
        ValueError: If the JSON is malformed or missing the "entries" key.
    """
    kb_path = Path(path)
    if not kb_path.exists():
        raise FileNotFoundError(
            f"Knowledge base not found at '{path}'. "
            "Pass the correct path with --kb or place knowledge_base.json "
            "in the working directory."
        )

    with kb_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if "entries" not in data:
        raise ValueError(
            f"Knowledge base at '{path}' must contain an 'entries' list."
        )

    return data


def make_kb_search_tool(kb: dict):
    """
    Factory that creates a `search_knowledge_base` tool pre-loaded with
    the given knowledge base.

    We use a factory (rather than a top-level function) so that the KB
    entries are captured in a closure at creation time. The agent never
    needs the KB path after this point — just the tool itself.

    Args:
        kb: Parsed knowledge base dictionary (output of `load_knowledge_base`).

    Returns:
        A LangChain `@tool`-decorated function ready to pass to `create_agent`.
    """
    entries: list[dict] = kb.get("entries", [])

    @tool
    def search_knowledge_base(query: str) -> str:
        """
        Search the company's internal knowledge base for entries relevant to
        the query. Use this tool whenever the user provides a product name or
        asks about a product — search for it to get the full context before
        generating any output.
        Returns up to 3 matching entries formatted as plain text.
        """
        if not entries:
            return "The knowledge base is empty."

        query_words = set(query.lower().split())

        # Score each entry by how many query words appear in its searchable text.
        # Simple keyword scoring — no embedding model needed for a demo.
        scored: list[tuple[int, dict]] = []
        for entry in entries:
            searchable = " ".join([
                entry.get("name", ""),
                entry.get("description", ""),
                entry.get("category", ""),
                " ".join(entry.get("tags", [])),
            ]).lower()

            score = sum(1 for word in query_words if word in searchable)
            if score > 0:
                scored.append((score, entry))

        if not scored:
            return "No relevant entries found in the knowledge base for that query."

        # Return the top 3 results, highest score first
        scored.sort(key=lambda x: x[0], reverse=True)
        top_entries = [entry for _, entry in scored[:3]]

        parts = []
        for entry in top_entries:
            parts.append(
                f"[{entry['id']}] {entry['name']} — Category: {entry['category']}\n"
                f"Description: {entry['description']}\n"
                f"Tags: {', '.join(entry.get('tags', []))}"
            )

        return "\n\n---\n\n".join(parts)

    return search_knowledge_base
