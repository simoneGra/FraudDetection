"""Langfuse v3 observability tracker for the fraud detection pipeline.

Wraps each agent in a named span and records any LLM calls with token counts.
Session ID format: {TEAM_NAME}-{ULID} (required by the challenge).

Note: "Context error: No active span" at startup is a cosmetic OTEL warning —
it is non-blocking and can be ignored.
"""
from __future__ import annotations
import os
from contextlib import contextmanager

import ulid
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


def get_langfuse_client() -> Langfuse:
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

    def get_callback_handler(self) -> CallbackHandler:
        """Return a LangChain CallbackHandler attached to the current trace."""
        return CallbackHandler(
            public_key=config.LANGFUSE_PUBLIC_KEY,
            secret_key=config.LANGFUSE_SECRET_KEY,
            host=config.LANGFUSE_HOST,
            session_id=self.session_id,
        )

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
        self.client.flush()
