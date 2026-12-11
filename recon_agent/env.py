"""Load credentials and project settings from this repo's `.env`. Keys are read at runtime and never printed.

Required: `LANGSMITH_API_KEY`.
Model calls go through the LangSmith LLM Gateway with that key by default. The gateway needs an
`OPENAI_API_KEY` workspace secret (Settings -> Secrets); without it model calls fail with 424.
To call OpenAI directly instead, set `MODEL_BASE_URL=https://api.openai.com/v1` and `MODEL_API_KEY`.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

GATEWAY_URL = os.getenv("MODEL_BASE_URL") or "https://gateway.smith.langchain.com/openai/v1"
DEFAULT_PROJECT = "bank-recon-prod"


def load_env() -> None:
    """Set LANGSMITH_* for tracing. Safe to call more than once."""
    load_dotenv(ROOT / ".env")
    # The offline tests turn tracing off and need no key.
    if not os.getenv("LANGSMITH_API_KEY") and os.getenv("LANGSMITH_TRACING") != "false":
        raise RuntimeError(f"No LangSmith key: copy .env.example to {ROOT / '.env'} and set LANGSMITH_API_KEY")
    os.environ.setdefault("LANGSMITH_PROJECT", DEFAULT_PROJECT)
    os.environ.setdefault("LANGSMITH_TRACING", "true")


def model_key() -> str:
    """The key for model calls: `MODEL_API_KEY` if set, otherwise the LangSmith key (for the gateway)."""
    load_env()
    return os.getenv("MODEL_API_KEY") or os.environ["LANGSMITH_API_KEY"]
