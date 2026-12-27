import pytest

from ai_service.core.config import Settings
from ai_service.llm_gateway.application.llm_routing_service import (
    DEFAULT_CHAIN,
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_OPENAI_MODEL,
    LlmRoutingService,
)
from ai_service.llm_gateway.infrastructure.providers import factory as provider_factory


def _settings(**overrides: object) -> Settings:
    base = {"llm_provider": "ollama", "ollama_model": "m1"}
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def test_falls_back_to_default_chain_when_unconfigured() -> None:
    settings = _settings(llm_provider="unknown-provider", llm_fallback_chain=None)
    service = LlmRoutingService(settings)

    assert service.resolve_chain() == list(DEFAULT_CHAIN)


def test_primary_model_is_placed_first_in_chain() -> None:
    settings = _settings(
        llm_provider="ollama", ollama_model="primary-model", llm_fallback_chain="a,b,primary-model"
    )
    service = LlmRoutingService(settings)

    assert service.resolve_chain() == ["primary-model", "a", "b"]


def test_resolve_chain_with_preferred_model_reorders() -> None:
    settings = _settings(
        llm_provider="ollama", ollama_model="primary-model", llm_fallback_chain="a,b"
    )
    service = LlmRoutingService(settings)

    assert service.resolve_chain(preferred_model="b") == ["b", "primary-model", "a"]


def test_groq_provider_defaults_to_known_model() -> None:
    settings = _settings(llm_provider="groq", groq_model=None, llm_fallback_chain=None)
    service = LlmRoutingService(settings)

    assert service.resolve_chain()[0] == DEFAULT_GROQ_MODEL


@pytest.mark.parametrize(
    ("provider", "field", "expected"),
    [
        ("openai", "openai_model", DEFAULT_OPENAI_MODEL),
        ("gemini", "google_model", DEFAULT_GEMINI_MODEL),
        ("groq", "groq_model", DEFAULT_GROQ_MODEL),
        ("claude", "claude_model", DEFAULT_CLAUDE_MODEL),
    ],
)
@pytest.mark.parametrize("configured_value", [None, "", "   "])
def test_provider_defaults_when_model_unset_or_blank(
    provider: str, field: str, expected: str, configured_value: str | None
) -> None:
    settings = _settings(
        llm_provider=provider,
        llm_fallback_chain=None,
        **{field: configured_value},
    )
    service = LlmRoutingService(settings)

    assert service.resolve_chain()[0] == expected


def test_provider_model_strips_whitespace() -> None:
    settings = _settings(
        llm_provider="openai",
        openai_model="  gpt-4o  ",
        llm_fallback_chain=None,
    )
    service = LlmRoutingService(settings)

    assert service.resolve_chain()[0] == "gpt-4o"


def test_ollama_blank_model_falls_back_to_default_chain() -> None:
    settings = _settings(
        llm_provider="ollama",
        ollama_model="   ",
        llm_fallback_chain=None,
    )
    service = LlmRoutingService(settings)

    assert service.resolve_chain() == list(DEFAULT_CHAIN)


def test_resolve_chain_ignores_blank_preferred_model_and_strips_valid() -> None:
    settings = _settings(
        llm_provider="ollama", ollama_model="primary-model", llm_fallback_chain="a,b"
    )
    service = LlmRoutingService(settings)

    assert service.resolve_chain(preferred_model="   ") == ["primary-model", "a", "b"]
    assert service.resolve_chain(preferred_model="  b  ") == ["b", "primary-model", "a"]


def test_provider_factory_uses_same_default_model_constants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[str, str]] = []

    class _DummyChatModel:
        def __init__(self, provider: str, **kwargs: object) -> None:
            captured.append((provider, str(kwargs["model"])))

    monkeypatch.setattr(
        "langchain_openai.ChatOpenAI",
        lambda **kwargs: _DummyChatModel("openai", **kwargs),
    )
    monkeypatch.setattr(
        "langchain_google_genai.ChatGoogleGenerativeAI",
        lambda **kwargs: _DummyChatModel("gemini", **kwargs),
    )
    monkeypatch.setattr(
        "langchain_groq.ChatGroq",
        lambda **kwargs: _DummyChatModel("groq", **kwargs),
    )
    monkeypatch.setattr(
        "langchain_anthropic.ChatAnthropic",
        lambda **kwargs: _DummyChatModel("claude", **kwargs),
    )

    provider_factory._openai_factory(_settings(llm_provider="openai", openai_model="   "))(None)
    provider_factory._gemini_factory(_settings(llm_provider="gemini", google_model="   "))(None)
    provider_factory._groq_factory(_settings(llm_provider="groq", groq_model="   "))(None)
    provider_factory._claude_factory(_settings(llm_provider="claude", claude_model="   "))(None)

    assert captured == [
        ("openai", DEFAULT_OPENAI_MODEL),
        ("gemini", DEFAULT_GEMINI_MODEL),
        ("groq", DEFAULT_GROQ_MODEL),
        ("claude", DEFAULT_CLAUDE_MODEL),
    ]
