"""Build a LLMClient from application settings."""

from api.backends.gcp_auth import resolve_token_provider
from api.services.agent.runtime import LLMClient


def build_model(settings) -> LLMClient:
    return LLMClient(
        base_url=settings.vlm_chat_openai_compatible_base_url,
        api_key=settings.vlm_chat_openai_compatible_api_key or "not-used",
        model=settings.vlm_chat_openai_compatible_model,
        token_provider=resolve_token_provider(
            settings.vlm_chat_openai_compatible_service_account_file,
            settings.vlm_chat_openai_compatible_service_account_json,
        ),
    )
