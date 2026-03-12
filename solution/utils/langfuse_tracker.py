"""Langfuse v4 observability tracker for the fraud detection pipeline.

Uses the v4 OTel-based API:
  - start_as_current_observation() creates a root span
  - propagate_attributes(session_id=...) tags all child spans with the session
  - CallbackHandler() auto-attaches to the current OTel span
  - flush() sends everything to Langfuse

Session ID format: {TEAM_NAME}-{ULID} (required by the challenge).
Gracefully degrades when credentials are not configured.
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


def generate_session_id() -> str:
    """Generate unique session ID: {TEAM_NAME}-{ULID}."""
    return f"{config.TEAM_NAME}-{ulid.new().str}"


# Module-level Langfuse client (singleton)
_langfuse_client = None

def _get_client():
    global _langfuse_client
    if _langfuse_client is None and _langfuse_available():
        # Reduce OTel exporter retry overhead: 1 retry max, 3s timeout per attempt
        os.environ.setdefault("OTEL_EXPORTER_OTLP_TIMEOUT", "3000")   # ms
        os.environ.setdefault("OTEL_BSP_MAX_EXPORT_BATCH_SIZE", "512")
        os.environ.setdefault("OTEL_BSP_EXPORT_TIMEOUT", "3000")       # ms
        from langfuse import Langfuse
        _langfuse_client = Langfuse(
            public_key=config.LANGFUSE_PUBLIC_KEY,
            secret_key=config.LANGFUSE_SECRET_KEY,
            host=config.LANGFUSE_HOST,
        )
    return _langfuse_client


def get_callback_handler(session_id: str):
    """Return a LangChain CallbackHandler that auto-attaches to the current span.

    Must be called inside an active observation context (start_as_current_observation).
    Session ID is propagated via propagate_attributes(), not set here.
    """
    if not _langfuse_available():
        return None
    try:
        from langfuse.langchain import CallbackHandler
        return CallbackHandler()
    except Exception:
        return None


class PipelineTracer:
    """Manages Langfuse v4 tracing for the pipeline.

    Usage:
        with PipelineTracer(session_id) as tracer:
            with tracer.agent_span("AgentName"):
                ...
    """

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.client = _get_client()
        self._root_span_cm = None
        self._attr_cm = None

    def __enter__(self):
        if self.client:
            from langfuse import propagate_attributes
            self._root_span_cm = self.client.start_as_current_observation(
                name="fraud_detection_pipeline",
                as_type="agent",
            )
            self._root_span_cm.__enter__()
            self._attr_cm = propagate_attributes(session_id=self.session_id)
            self._attr_cm.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._attr_cm:
            self._attr_cm.__exit__(exc_type, exc_val, exc_tb)
        if self._root_span_cm:
            self._root_span_cm.__exit__(exc_type, exc_val, exc_tb)
        self.flush()
        return False

    def get_callback_handler(self):
        """Return a CallbackHandler tagged with the pipeline session ID."""
        return get_callback_handler(self.session_id)

    @contextmanager
    def agent_span(self, agent_name: str):
        """Context manager that wraps an agent's execution in a named span."""
        print(f"[{agent_name}] starting...")
        if self.client:
            with self.client.start_as_current_observation(name=agent_name, as_type="span"):
                try:
                    yield
                finally:
                    print(f"[{agent_name}] done.")
        else:
            try:
                yield
            finally:
                print(f"[{agent_name}] done.")

    def flush(self) -> None:
        """Flush all pending Langfuse events to the server."""
        if self.client:
            self.client.flush()
