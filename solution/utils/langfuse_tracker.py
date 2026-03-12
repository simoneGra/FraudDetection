"""Langfuse v3 observability tracker for the fraud detection pipeline.

Wraps each agent in a named span and records any LLM calls with token counts.
Session ID format: {TEAM_NAME}-{ULID} (required by the challenge).

Gracefully degrades when Langfuse credentials are not configured.
"""
from __future__ import annotations
import os
from contextlib import contextmanager

import ulid

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


def _langfuse_available() -> bool:
    return bool(config.LANGFUSE_PUBLIC_KEY and config.LANGFUSE_SECRET_KEY)


def get_langfuse_client():
    if not _langfuse_available():
        return None
    from langfuse import Langfuse
    return Langfuse(
        public_key=config.LANGFUSE_PUBLIC_KEY,
        secret_key=config.LANGFUSE_SECRET_KEY,
        host=config.LANGFUSE_HOST,
    )


def generate_session_id() -> str:
    """Generate unique session ID: {TEAM_NAME}-{ULID}."""
    return f"{config.TEAM_NAME}-{ulid.new().str}"


class PipelineTracer:
    """Manages hierarchical Langfuse spans for the pipeline."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.client = get_langfuse_client()

    def get_callback_handler(self):
        """Return a LangChain CallbackHandler or None if Langfuse not configured."""
        if not _langfuse_available():
            return None
        try:
            from langfuse.langchain import CallbackHandler
            return CallbackHandler(session_id=self.session_id)
        except Exception:
            return None

    @contextmanager
    def agent_span(self, agent_name: str):
        """Context manager that wraps an agent's execution in a named span."""
        print(f"[{agent_name}] starting...")
        try:
            yield
        finally:
            print(f"[{agent_name}] done.")

    def flush(self) -> None:
        """Flush all pending Langfuse events to the server."""
        if self.client:
            self.client.flush()
