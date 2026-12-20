"""LLM configuration, derived from the central Settings (which validates it at start-up)."""
from dataclasses import dataclass

from pydantic import SecretStr

from app.core.config import Settings


@dataclass(frozen=True)
class LLMConfig:
    provider: str  # "anthropic" | "openai" (the latter covers any OpenAI-compatible API)
    model: str
    api_key: SecretStr | None
    base_url: str | None
    max_tokens: int
    temperature: float
    timeout_seconds: float
    max_retries: int

    @classmethod
    def from_settings(cls, settings: Settings) -> "LLMConfig | None":
        """Return None when no provider is configured (the app then runs without answer generation).

        Settings has already checked that model/key are present for the chosen provider, so an invalid
        configuration stops the server at start-up instead of failing on the first question.
        """
        if not settings.llm_provider or not settings.llm_model:
            return None
        return cls(
            provider=settings.llm_provider,
            model=settings.llm_model,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            max_tokens=settings.llm_max_tokens,
            temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
