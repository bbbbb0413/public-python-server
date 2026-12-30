import logging
import re
from collections.abc import Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from ai_service.core.config import Settings
from ai_service.llm_gateway.application.llm_routing_service import (
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_OPENAI_MODEL,
)
from ai_service.llm_gateway.infrastructure.providers.langchain_provider import (
    LangChainLlmProvider,
)
from ai_service.llm_gateway.schemas import LlmOptions

logger = logging.getLogger(__name__)

ChatModelFactory = Callable[[LlmOptions | None], BaseChatModel]

SUPPORTED_PROVIDERS: tuple[str, ...] = ("openai", "gemini", "groq", "ollama", "claude")
_OPENAI_MODEL_PATTERN = re.compile(r"^(?:gpt-|chatgpt-|o[134](?:$|[-.]))")


def _clean_model(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _resolve_default_provider(settings: Settings) -> str:
    provider = (settings.llm_provider or "").strip().lower()
    if provider in SUPPORTED_PROVIDERS:
        return provider
    return "claude"


def resolve_provider_for_model(model: str | None, settings: Settings) -> str:
    default_provider = _resolve_default_provider(settings)
    cleaned = _clean_model(model)
    if cleaned is None:
        return default_provider

    configured_models: dict[str, str | None] = {
        "openai": _clean_model(settings.openai_model),
        "gemini": _clean_model(settings.google_model),
        "groq": _clean_model(settings.groq_model),
        "ollama": _clean_model(settings.ollama_model),
        "claude": _clean_model(settings.claude_model),
    }
    if configured_models[default_provider] == cleaned:
        return default_provider
    for provider in SUPPORTED_PROVIDERS:
        if provider != default_provider and configured_models[provider] == cleaned:
            return provider

    lowered = cleaned.lower()
    if lowered.startswith("claude"):
        return "claude"
    if _OPENAI_MODEL_PATTERN.match(lowered):
        return "openai"
    if lowered.startswith("gemini"):
        return "gemini"
    if lowered == DEFAULT_GROQ_MODEL.lower():
        return "groq"
    if ":" in cleaned:
        return "ollama"

    return default_provider


def build_llm_provider(settings: Settings) -> LangChainLlmProvider:
    raw_provider = (settings.llm_provider or "").strip().lower()
    if raw_provider not in SUPPORTED_PROVIDERS:
        logger.warning(
            "알 수 없는 llm_provider '%s'; 기본 프로바이더 'claude'로 폴백합니다.",
            settings.llm_provider,
        )

    factories: dict[str, ChatModelFactory] = {
        "openai": _openai_factory(settings),
        "gemini": _gemini_factory(settings),
        "groq": _groq_factory(settings),
        "ollama": _ollama_factory(settings),
        "claude": _claude_factory(settings),
    }

    def dispatch_factory(options: LlmOptions | None) -> BaseChatModel:
        model = options.model if options is not None else None
        target_provider = resolve_provider_for_model(model, settings)
        return factories[target_provider](options)

    return LangChainLlmProvider(dispatch_factory)


def _apply_options(kwargs: dict[str, Any], options: LlmOptions | None) -> dict[str, Any]:
    if options is None:
        return kwargs
    if options.temperature is not None:
        kwargs["temperature"] = options.temperature
    if options.max_tokens is not None:
        kwargs["max_tokens"] = options.max_tokens
    return kwargs


def _openai_factory(settings: Settings) -> ChatModelFactory:
    default_model = _clean_model(settings.openai_model) or DEFAULT_OPENAI_MODEL

    def factory(options: LlmOptions | None) -> BaseChatModel:
        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {
            "api_key": settings.openai_api_key,
            "model": (_clean_model(options.model) if options else None) or default_model,
        }
        return ChatOpenAI(**_apply_options(kwargs, options))

    return factory


def _gemini_factory(settings: Settings) -> ChatModelFactory:
    default_model = _clean_model(settings.google_model) or DEFAULT_GEMINI_MODEL

    def factory(options: LlmOptions | None) -> BaseChatModel:
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs: dict[str, Any] = {
            "google_api_key": settings.google_api_key,
            "model": (_clean_model(options.model) if options else None) or default_model,
        }
        return ChatGoogleGenerativeAI(**_apply_options(kwargs, options))

    return factory


def _groq_factory(settings: Settings) -> ChatModelFactory:
    default_model = _clean_model(settings.groq_model) or DEFAULT_GROQ_MODEL

    def factory(options: LlmOptions | None) -> BaseChatModel:
        from langchain_groq import ChatGroq

        kwargs: dict[str, Any] = {
            "api_key": settings.groq_api_key,
            "model": (_clean_model(options.model) if options else None) or default_model,
        }
        return ChatGroq(**_apply_options(kwargs, options))

    return factory


def _ollama_factory(settings: Settings) -> ChatModelFactory:
    default_model = _clean_model(settings.ollama_model) or settings.ollama_model

    def factory(options: LlmOptions | None) -> BaseChatModel:
        from langchain_ollama import ChatOllama

        kwargs: dict[str, Any] = {
            "base_url": settings.ollama_base_url,
            "model": (_clean_model(options.model) if options else None) or default_model,
        }
        return ChatOllama(**_apply_options(kwargs, options))

    return factory


def _claude_factory(settings: Settings) -> ChatModelFactory:
    default_model = _clean_model(settings.claude_model) or DEFAULT_CLAUDE_MODEL

    def factory(options: LlmOptions | None) -> BaseChatModel:
        from langchain_anthropic import ChatAnthropic

        kwargs: dict[str, Any] = {
            "api_key": settings.anthropic_api_key,
            "model": (_clean_model(options.model) if options else None) or default_model,
        }
        return ChatAnthropic(**_apply_options(kwargs, options))

    return factory


__all__ = [
    "SUPPORTED_PROVIDERS",
    "build_llm_provider",
    "resolve_provider_for_model",
]
