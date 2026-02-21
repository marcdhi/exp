"""
LLM configuration for the company's OpenAI-compatible endpoint.

All sensitive values (API key, endpoint URL) are loaded from environment
variables so credentials are never hard-coded in source. Copy .env.example
to .env and fill in the values before running.
"""

import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Load .env file if it exists. This is a no-op in environments where vars
# are already injected (e.g., CI, Docker), so it's safe to always call.
load_dotenv()


def get_llm() -> ChatOpenAI:
    """
    Build and return a ChatOpenAI instance pointed at the company's
    OpenAI-compatible endpoint.

    Required environment variables:
        COMPANY_API_URL  - Base URL of the company LLM endpoint (e.g. https://...)
        COMPANY_API_KEY  - API key for authentication

    Optional environment variables:
        MODEL_NAME       - Model to use (default: gpt-4o)
        PROJECT_NAME     - Identifier shown in logs/traces (default: langchain-agent)
    """
    api_url = os.environ.get("COMPANY_API_URL")
    api_key = os.environ.get("COMPANY_API_KEY")
    model_name = os.environ.get("MODEL_NAME", "gpt-4o")

    if not api_url or not api_key:
        raise EnvironmentError(
            "COMPANY_API_URL and COMPANY_API_KEY must be set. "
            "Copy .env.example to .env and fill in the values."
        )

    # ChatOpenAI from langchain-openai supports any OpenAI-compatible endpoint
    # via `base_url`. The `api_key` and `model` are forwarded directly to the
    # underlying openai.OpenAI client.
    return ChatOpenAI(
        model=model_name,
        base_url=api_url,
        api_key=api_key,
        temperature=0,  # deterministic output — important for structured JSON responses
        # If the model name isn't recognised by tiktoken (used for token counting),
        # point it at a known model so counting doesn't crash at runtime.
        tiktoken_model_name="gpt-4o",
    )
