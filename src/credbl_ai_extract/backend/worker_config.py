from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class WorkerConfig:
    """Runtime configuration loaded from environment variables (worker + reindex CLI)."""

    aws_region: Optional[str]
    aws_profile: Optional[str]
    queue_name: str
    embedding_model: str
    vector_db_url: str
    vector_db_collection: str
    llama_parse_result_type: str
    max_number_of_messages: int
    wait_time_seconds: int
    visibility_timeout_seconds: int


def load_worker_config() -> WorkerConfig:
    """Read worker settings from environment with safe defaults."""
    return WorkerConfig(
        aws_region=(os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "").strip() or None,
        aws_profile=os.getenv("AWS_PROFILE", "").strip() or None,
        queue_name=os.getenv("CREDBL_PDF_QUEUE_NAME", "").strip(),
        embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-2.5-flash").strip(),
        vector_db_url=os.getenv("CREDBL_VECTORDB_URL", "http://localhost:6333").strip(),
        vector_db_collection=os.getenv("CREDBL_VECTORDB_COLLECTION", "credbl_doc_chunks").strip(),
        llama_parse_result_type=os.getenv("CREDBL_LLAMA_PARSE_RESULT_TYPE", "markdown").strip(),
        max_number_of_messages=int(os.getenv("CREDBL_WORKER_BATCH_SIZE", "5")),
        wait_time_seconds=int(os.getenv("CREDBL_WORKER_WAIT_SECONDS", "20")),
        visibility_timeout_seconds=int(os.getenv("CREDBL_WORKER_VISIBILITY_TIMEOUT_SECONDS", "600")),
    )
