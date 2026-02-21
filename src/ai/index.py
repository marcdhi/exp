"""
Agent setup for the company knowledge base assistant.

Public API:
    create_kb_agent(kb_path)  - Build a LangChain agent loaded with a JSON knowledge base.
    run_agent(agent, message, thread_id) - Send one message and get a structured response.

Design notes:
    - `create_agent` from langchain.agents is the high-level factory introduced in
      LangChain 1.x. It wraps LangGraph's `create_react_agent` and adds structured
      output support via `ToolStrategy`.
    - `InMemorySaver` keeps conversation history in memory keyed by `thread_id`.
      Each unique thread_id is an independent conversation session.
    - `ToolStrategy(AgentResponse)` instructs the agent to always return a JSON
      object matching the `AgentResponse` Pydantic model instead of free-form text.
      This is the key mechanism that makes output machine-readable.
    - Pydantic is used instead of dataclasses for `AgentResponse` because it gives
      us field-level validation, JSON schema generation, and better compatibility
      with LangChain's structured output tooling out of the box.
"""

from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langgraph.checkpoint.memory import InMemorySaver

from .config import get_llm
from .prompts import SYSTEM_PROMPT
from .tools import load_knowledge_base, make_kb_search_tool


class AgentResponse(BaseModel):
    """
    Structured JSON response returned by the agent after each conversation turn.

    Using Pydantic (instead of free-form text) means callers can access
    individual fields programmatically — no string parsing required. Pydantic
    also gives us automatic JSON schema generation, which ToolStrategy uses to
    instruct the LLM on the exact shape it must return.

    Fields:
        answer           - The agent's direct answer to the user's question.
        sources          - Comma-separated KB entry IDs that were referenced
                           (e.g. "P001, P003"). None if no KB entries were used.
        needs_escalation - True when the agent couldn't fully answer from the KB
                           and the user should contact a human for follow-up.
    """

    answer: str = Field(description="The agent's direct answer to the user's question.")
    sources: str | None = Field(
        default=None,
        description="Comma-separated KB entry IDs referenced (e.g. 'P001, P003'). None if none used.",
    )
    needs_escalation: bool = Field(
        default=False,
        description="True if the KB did not have enough info and a human should follow up.",
    )


def create_kb_agent(kb_path: str):
    """
    Build and return a compiled LangGraph agent loaded with a JSON knowledge base.

    The agent is configured with:
        - The company's OpenAI-compatible LLM (credentials from env vars via config.py)
        - A `search_knowledge_base` tool that queries the JSON file at `kb_path`
        - In-memory conversation history (InMemorySaver), keyed by thread_id
        - Structured JSON output enforced via ToolStrategy + AgentResponse

    Args:
        kb_path: Path to the knowledge base JSON file (relative or absolute).

    Returns:
        A compiled LangGraph CompiledStateGraph ready to invoke.

    Raises:
        FileNotFoundError: If the knowledge base file doesn't exist.
        EnvironmentError: If required env vars (COMPANY_API_URL, COMPANY_API_KEY) are missing.
    """
    # Load the KB once — the search tool captures it in a closure so it's
    # only read from disk here, not on every agent invocation.
    kb = load_knowledge_base(kb_path)
    search_tool = make_kb_search_tool(kb)

    llm = get_llm()

    # InMemorySaver persists the full message history for each thread_id.
    # Conversations are isolated — different thread_ids don't share history.
    checkpointer = InMemorySaver()

    agent = create_agent(
        model=llm,
        system_prompt=SYSTEM_PROMPT,
        tools=[search_tool],
        # ToolStrategy wraps AgentResponse so the LLM always returns a JSON
        # object matching that schema rather than an unstructured string.
        response_format=ToolStrategy(AgentResponse),
        checkpointer=checkpointer,
    )

    return agent


def run_agent(agent, message: str, thread_id: str) -> AgentResponse:
    """
    Send a user message to the agent and return the structured response.

    The `thread_id` is used to look up (or create) a conversation session in
    the checkpointer. Pass the same thread_id across multiple calls to maintain
    conversational context (i.e., the agent remembers previous turns).

    Args:
        agent:     The compiled agent returned by `create_kb_agent`.
        message:   The user's input text.
        thread_id: Unique identifier for this conversation session.

    Returns:
        An `AgentResponse` Pydantic model instance with `answer`, `sources`, and
        `needs_escalation` fields populated by the model.
    """
    config = {"configurable": {"thread_id": thread_id}}

    result = agent.invoke(
        {"messages": [{"role": "user", "content": message}]},
        config=config,
    )

    # `structured_response` is injected by ToolStrategy and contains an
    # instance of AgentResponse populated by the model.
    return result["structured_response"]
