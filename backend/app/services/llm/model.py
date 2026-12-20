"""The LLM boundary. The rest of ResearchPilot only ever sees a LangChain `BaseChatModel`.

All provider-specific knowledge lives in this file:
  * `build_chat_model`   - config -> ChatAnthropic / ChatOpenAI
  * `structured_runnable` - how to ask a model for schema-shaped output
  * `translate_llm_error` - provider exceptions -> short, user-safe messages
"""
import logging
from typing import Any

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable

from app.services.llm.config import LLMConfig
from app.services.rag.errors import LLMError

logger = logging.getLogger("researchpilot.llm")


def build_chat_model(config: LLMConfig, *, http_client: httpx.Client | None = None) -> BaseChatModel:
    """Create the chat model for the configured provider.

    `http_client` is only used by tests (to run the real LangChain model against a mock transport).
    """
    key = config.api_key.get_secret_value() if config.api_key else None
    if config.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model_name=config.model,
            api_key=key or "",
            base_url=config.base_url,
            temperature=config.temperature,
            max_tokens_to_sample=config.max_tokens,
            timeout=config.timeout_seconds,
            max_retries=config.max_retries,
        )
    if config.provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=config.model,
            # A keyless local server (e.g. Ollama) still needs a non-empty placeholder for the client.
            api_key=key or "not-needed",
            base_url=config.base_url,
            temperature=config.temperature,
            max_completion_tokens=config.max_tokens,
            timeout=config.timeout_seconds,
            max_retries=config.max_retries,
            http_client=http_client,
        )
    raise ValueError(f"Unsupported LLM provider: {config.provider!r}")


def structured_runnable(model: BaseChatModel, schema: type) -> Runnable | None:
    """`model` constrained to return `schema`, or None if this model can't do structured output.

    Tool/function calling is used for every provider because it is the most widely supported way
    (OpenAI's newer `json_schema` mode is not available on many OpenAI-compatible servers).
    """
    try:
        return model.with_structured_output(schema, method="function_calling")  # type: ignore[call-arg]
    except TypeError:
        try:  # a model whose with_structured_output has no `method` argument
            return model.with_structured_output(schema)
        except NotImplementedError:
            return None
    except NotImplementedError:
        return None


def translate_llm_error(exc: BaseException) -> LLMError:
    """Map any provider/LangChain exception to a short message that is safe to show.

    Only the exception class and HTTP status are logged: provider error bodies can echo the prompt,
    which contains the user's documents.
    """
    status: Any = getattr(exc, "status_code", None)
    name = type(exc).__name__
    logger.error("LLM call failed: %s (status=%s)", name, status)

    if isinstance(exc, httpx.TimeoutException) or "Timeout" in name:
        return LLMError("The AI service took too long to respond. Please try again.")
    if isinstance(status, int):
        if status in (401, 403):
            return LLMError("The AI service rejected the server's credentials. Contact the administrator.")
        if status == 404:
            return LLMError("The configured AI model wasn't found. Contact the administrator.")
        if status == 429:
            return LLMError("The AI service is busy. Please try again in a moment.")
        if status == 400:
            return LLMError("The AI service couldn't process this request. Contact the administrator if it keeps happening.")
        return LLMError("The AI service returned an error. Please try again.")
    if isinstance(exc, (httpx.HTTPError, ConnectionError)) or "Connection" in name:
        return LLMError("Couldn't reach the AI service. Please try again.")
    if isinstance(exc, OutputParserException):
        return LLMError("The AI service returned an answer in an unexpected format. Please try again.")
    return LLMError("The AI service failed. Please try again.")
