import logging

from ai_service.core.config import Settings

logger = logging.getLogger(__name__)

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_GEMINI_MODEL = "gemini-1.5-flash"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-6"
DEFAULT_CHAIN = [DEFAULT_CLAUDE_MODEL]


def _clean_model(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


class LlmRoutingService:
    def __init__(self, settings: Settings) -> None:
        raw = settings.llm_fallback_chain
        parsed = [m.strip() for m in raw.split(",") if m.strip()] if raw else []
        raw_chain = parsed or list(DEFAULT_CHAIN)

        primary_model = self._resolve_provider_model(settings)
        if primary_model:
            self._chain = [primary_model, *[m for m in raw_chain if m != primary_model]]
        else:
            self._chain = raw_chain

        logger.info("LLM fallback chain: %s", " → ".join(self._chain))

    @staticmethod
    def _resolve_provider_model(settings: Settings) -> str | None:
        provider = settings.llm_provider
        if provider == "groq":
            return _clean_model(settings.groq_model) or DEFAULT_GROQ_MODEL
        if provider == "ollama":
            return _clean_model(settings.ollama_model)
        if provider == "openai":
            return _clean_model(settings.openai_model) or DEFAULT_OPENAI_MODEL
        if provider == "claude":
            return _clean_model(settings.claude_model) or DEFAULT_CLAUDE_MODEL
        if provider == "gemini":
            return _clean_model(settings.google_model) or DEFAULT_GEMINI_MODEL
        return None

    def resolve_chain(self, preferred_model: str | None = None) -> list[str]:
        cleaned = _clean_model(preferred_model)
        if not cleaned:
            return list(self._chain)
        without = [m for m in self._chain if m != cleaned]
        return [cleaned, *without]


__all__ = [
    "DEFAULT_CHAIN",
    "DEFAULT_CLAUDE_MODEL",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_GROQ_MODEL",
    "DEFAULT_OPENAI_MODEL",
    "LlmRoutingService",
]
