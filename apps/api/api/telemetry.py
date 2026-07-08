# apps/api/telemetry.py
"""OpenTelemetry setup for optional Arize Phoenix AI traces."""

from fastapi import FastAPI
from openinference.instrumentation.openai import OpenAIInstrumentor
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor


def setup_telemetry(app: FastAPI, settings) -> None:
    """Wire OTel with Phoenix as trace backend.

    Call once after creating the FastAPI app, before first request.
    If Phoenix is unreachable, BatchSpanProcessor fails silently — app stays up.
    """
    if not settings.phoenix_tracing_enabled:
        return

    resource = Resource.create({"service.name": "openvideosearch-api"})
    provider = TracerProvider(resource=resource)
    endpoint = settings.phoenix_collector_endpoint.rstrip("/")
    exporter = OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces")
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    # Instrument the OpenAI SDK so every LLM call gets a child span with the
    # full message list (system prompt, user prompt, assistant reply, token counts).
    OpenAIInstrumentor().instrument()
