from app.config import Settings
from app.providers.base import LLMProvider, ProviderError
from app.providers.mock import MockProvider, ScriptedProvider


def build_provider(settings: Settings) -> LLMProvider:
    """Pick the provider from LLM_PROVIDER. Defaults to the keyless mock."""
    choice = settings.llm_provider.lower()
    if choice == "mock":
        return MockProvider()
    if choice == "openai":
        from app.providers.openai_provider import OpenAIProvider

        return OpenAIProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            base_url=settings.openai_base_url,
            timeout_s=settings.llm_timeout_s,
        )
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r} (use 'mock' or 'openai')")


__all__ = ["LLMProvider", "ProviderError", "MockProvider", "ScriptedProvider", "build_provider"]
