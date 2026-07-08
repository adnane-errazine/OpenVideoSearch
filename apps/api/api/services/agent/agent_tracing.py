"""OpenTelemetry helpers for agent-run traces in Phoenix."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

TRACER_NAME = "openvideosearch.agent"


def tracer():
    return trace.get_tracer(TRACER_NAME)


@contextmanager
def agent_span(
    settings,
    name: str,
    *,
    kind: str = "CHAIN",
    attributes: dict[str, Any] | None = None,
    input_value: Any | None = None,
) -> Iterator[Span]:
    """Create a Phoenix-friendly span without forcing tracing to be globally enabled."""
    with tracer().start_as_current_span(name) as span:
        set_agent_attributes(span, {"openinference.span.kind": kind, **(attributes or {})})
        if input_value is not None:
            set_payload_attribute(settings, span, "input.value", input_value)
        yield span


def set_agent_attributes(span: Span, attributes: dict[str, Any]) -> None:
    safe = {key: _attribute_value(value) for key, value in attributes.items() if value is not None}
    if safe:
        span.set_attributes(safe)


def set_payload_attribute(settings, span: Span, key: str, value: Any) -> None:
    if not settings.agent_trace_payloads_enabled:
        return
    span.set_attribute(key, _truncate(_stringify(value), settings.agent_trace_payload_max_chars))


def add_span_event(name: str, attributes: dict[str, Any] | None = None) -> None:
    span = trace.get_current_span()
    span.add_event(
        name,
        {
            key: _attribute_value(value)
            for key, value in (attributes or {}).items()
            if value is not None
        },
    )


def record_span_exception(span: Span, exc: Exception) -> None:
    span.record_exception(exc)
    span.set_status(Status(StatusCode.ERROR, str(exc)))


def _attribute_value(value: Any) -> str | bool | int | float:
    if isinstance(value, (str, bool, int, float)):
        return value
    return _stringify(value)


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    if hasattr(value, "model_dump"):
        value = value.model_dump()
    return json.dumps(value, default=str, ensure_ascii=False)


def _truncate(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    return f"{value[:max_chars]}\n[truncated to {max_chars} chars]"
