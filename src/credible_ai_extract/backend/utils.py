import os

from dotenv import load_dotenv

load_dotenv()

def require_llama_cloud_api_key() -> str:
    key = os.getenv("LLAMA_CLOUD_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing LLAMA_CLOUD_API_KEY for LlamaParse.")
    return key