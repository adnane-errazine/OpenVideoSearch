"""Output handlers — parse the final LLM response into the expected output type.

Two concrete handlers:

PlainTextOutputHandler (output_type=str):
  The orchestrator uses this. The final assistant message content is returned as-is.
  No response_format constraint is sent to the API.

StructuredOutputHandler (output_type=BaseModel subclass):
  The searcher uses this to return a SearcherHandoff. Provides a json_schema
  response_format that is sent alongside tools on every API call. On tool-calling
  rounds the schema is a no-op (the model returns tool_calls, not content). On the
  final content round the model outputs structured JSON that is parsed with
  model_validate_json(); on failure, ValidationFailed is raised so the loop retries
  with retry_feedback() injected as a corrective user message.

Protocol note: OutputHandler is a runtime_checkable Protocol. build_output_handler()
selects the right implementation based on whether output_type is str or a BaseModel
subclass. Any other type defaults to PlainTextOutputHandler.
"""

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ValidationError

from .errors import ValidationFailed


@runtime_checkable
class OutputHandler(Protocol):
    def response_format(self) -> dict | None: ...
    def parse(self, content: str): ...
    def retry_feedback(self, error: Exception) -> str: ...


class PlainTextOutputHandler:
    def response_format(self) -> dict | None:
        return None

    def parse(self, content: str) -> str:
        return content

    def retry_feedback(self, error: Exception) -> str:
        return f"Output validation failed: {error}. Please try again."


def _normalize_for_strict(schema: dict) -> dict:
    """Recursively prepare a JSON schema for OpenAI strict response_format.

    OpenAI strict mode requires on every object:
      - additionalProperties: false
      - required: [list of every key in properties]
    Pydantic's model_json_schema() omits both for fields that have defaults.
    """
    if not isinstance(schema, dict):
        return schema
    schema = dict(schema)
    if schema.get("type") == "object" or "properties" in schema:
        schema["additionalProperties"] = False
        if "properties" in schema:
            schema["required"] = list(schema["properties"].keys())
            schema["properties"] = {
                k: _normalize_for_strict(v) for k, v in schema["properties"].items()
            }
    for key in ("definitions", "$defs"):
        if key in schema:
            schema[key] = {k: _normalize_for_strict(v) for k, v in schema[key].items()}
    for key in ("items", "prefixItems", "additionalItems"):
        if key in schema:
            schema[key] = _normalize_for_strict(schema[key])
    for key in ("allOf", "anyOf", "oneOf"):
        if key in schema:
            schema[key] = [_normalize_for_strict(s) for s in schema[key]]
    return schema


class StructuredOutputHandler:
    def __init__(self, model_cls: type[BaseModel]) -> None:
        self._model_cls = model_cls

    def response_format(self) -> dict | None:
        schema = _normalize_for_strict(self._model_cls.model_json_schema())
        name = self._model_cls.__name__
        return {
            "type": "json_schema",
            "json_schema": {
                "name": name,
                "schema": schema,
                "strict": True,
            },
        }

    def parse(self, content: str) -> BaseModel:
        try:
            return self._model_cls.model_validate_json(content)
        except (ValidationError, ValueError) as exc:
            raise ValidationFailed(str(exc)) from exc

    def retry_feedback(self, error: Exception) -> str:
        return (
            f"Output validation failed: {error}. "
            f"Please respond with valid JSON matching the {self._model_cls.__name__} schema."
        )


def build_output_handler(output_type: type) -> OutputHandler:
    if output_type is str:
        return PlainTextOutputHandler()
    if isinstance(output_type, type) and issubclass(output_type, BaseModel):
        return StructuredOutputHandler(output_type)
    return PlainTextOutputHandler()
