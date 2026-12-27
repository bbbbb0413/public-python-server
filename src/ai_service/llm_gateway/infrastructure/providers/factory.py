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

ChatModelFactory = Callable[[LlmOptions | None], BaseChatModel]


def _clean_model(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def build_llm_provider(settings: Settings) -> LangChainLlmProvider:
    provider = settings.llm_provider

    if provider == "openai":
        return LangChainLlmProvider(_openai_factory(settings))
    if provider == "gemini":
        return LangChainLlmProvider(_gemini_factory(settings))
    if provider == "groq":
        return LangChainLlmProvider(_groq_factory(settings))
    if provider == "ollama":
        return LangChainLlmProvider(_ollama_factory(settings))
    return LangChainLlmProvider(_claude_factory(settings))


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
