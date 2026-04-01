import os
from typing import Literal
from llama_index.llms.google_genai import GoogleGenAI


from dotenv import load_dotenv

load_dotenv()

ParseTier = Literal["fast", "cost_effective", "agentic", "agentic_plus"]

def require_llama_cloud_api_key() -> str:
    key = os.getenv("LLAMA_CLOUD_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing LLAMA_CLOUD_API_KEY for LlamaParse.")
    return key

def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}

def build_chat_llm() -> GoogleGenAI:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY.")
    model = os.getenv("GEMINI_CHAT_MODEL", "models/gemini-2.5-flash").strip()
    # No built_in_tool => no Google Search / URL grounding; model only sees our prompt + context.
    return GoogleGenAI(model=model, api_key=api_key, built_in_tool=None)

def llama_cloud_project_id() -> str | None:
    v = (os.getenv("LLAMA_CLOUD_PROJECT_ID") or "").strip()
    return v or None


def llama_cloud_organization_id() -> str | None:
    v = (os.getenv("LLAMA_CLOUD_ORGANIZATION_ID") or "").strip()
    return v or None


def default_tier() -> ParseTier:
    raw = (os.getenv("CREDIBLE_LLAMA_PARSE_TIER") or "agentic_plus").strip().lower()
    if raw in ("fast", "cost_effective", "agentic", "agentic_plus"):
        return raw  # type: ignore[return-value]
    return "agentic_plus"


def require_llama_cloud_api_key() -> str:
    key = os.getenv("LLAMA_CLOUD_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing LLAMA_CLOUD_API_KEY for LlamaParse.")
    return key