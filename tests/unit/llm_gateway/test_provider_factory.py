import logging
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest

from ai_service.core.config import Settings
from ai_service.llm_gateway.application.cost_tracking_service import CostTrackingService
from ai_service.llm_gateway.application.fallback_service import FallbackService
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.application.llm_routing_service import (
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_GROQ_MODEL,
    LlmRoutingService,
)
from ai_service.llm_gateway.infrastructure.providers.factory import (
    SUPPORTED_PROVIDERS,
    build_llm_provider,
    resolve_provider_for_model,
)
from ai_service.llm_gateway.schemas import GatewayCallCommand, LlmMessage, LlmOptions
from tests.unit.llm_gateway.fakes import FakeCircuitBreaker, FakeLlmCostLogRepository


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "llm_provider": "groq",
        "groq_model": "openai/gpt-oss-120b",
        "groq_api_key": "g-key",
        "ollama_model": "phi4:14b",
        "ollama_base_url": "http://localhost:11434",
        "openai_api_key": "o-key",
        "anthropic_api_key": "a-key",
        "google_api_key": "gg-key",
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


class _HttpStatusError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class _FakeChatModel:
    def __init__(
        self,
        provider: str,
        kwargs: dict[str, Any],
        calls: list[tuple[str, dict[str, Any]]],
        behaviors: dict[tuple[str, str], list[str] | Exception],
    ) -> None:
        self._provider = provider
        self._kwargs = dict(kwargs)
        self._calls = calls
        self._behaviors = behaviors
        self._calls.append((provider, dict(kwargs)))

    async def ainvoke(self, messages: Any) -> SimpleNamespace:
        model = str(self._kwargs["model"])
        behavior = self._behaviors.get((self._provider, model), ["ok"])
        if isinstance(behavior, Exception):
            raise behavior
        return SimpleNamespace(content="".join(behavior))

    async def astream(self, messages: Any) -> AsyncIterator[SimpleNamespace]:
        model = str(self._kwargs["model"])
        behavior = self._behaviors.get((self._provider, model), ["ok"])
        if isinstance(behavior, Exception):
            raise behavior
        for token in behavior:
            yield SimpleNamespace(content=token)


def _patch_all_chat_models(
    monkeypatch: pytest.MonkeyPatch,
    behaviors: dict[tuple[str, str], list[str] | Exception],
) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []

    def _make(provider: str) -> Any:
        def _factory(**kwargs: Any) -> _FakeChatModel:
            return _FakeChatModel(provider, kwargs, calls, behaviors)

        return _factory

    monkeypatch.setattr("langchain_openai.ChatOpenAI", _make("openai"))
    monkeypatch.setattr("langchain_google_genai.ChatGoogleGenerativeAI", _make("gemini"))
    monkeypatch.setattr("langchain_groq.ChatGroq", _make("groq"))
    monkeypatch.setattr("langchain_ollama.ChatOllama", _make("ollama"))
    monkeypatch.setattr("langchain_anthropic.ChatAnthropic", _make("claude"))
    return calls


def test_supported_providers_constant() -> None:
    assert SUPPORTED_PROVIDERS == ("openai", "gemini", "groq", "ollama", "claude")


def test_resolve_provider_matches_configured_models_first() -> None:
    settings = _settings(
        llm_provider="groq",
        groq_model="  openai/gpt-oss-120b  ",
        ollama_model="  phi4:14b  ",
        openai_model="custom-openai-endpoint",
        google_model="custom-gemini-endpoint",
        claude_model="custom-claude-endpoint",
    )

    assert resolve_provider_for_model("openai/gpt-oss-120b", settings) == "groq"
    assert resolve_provider_for_model("  openai/gpt-oss-120b  ", settings) == "groq"
    assert resolve_provider_for_model("phi4:14b", settings) == "ollama"
    assert resolve_provider_for_model("custom-openai-endpoint", settings) == "openai"
    assert resolve_provider_for_model("custom-gemini-endpoint", settings) == "gemini"
    assert resolve_provider_for_model("custom-claude-endpoint", settings) == "claude"


def test_resolve_provider_prioritizes_primary_provider_over_other_configs_and_prefixes() -> None:
    shared = _settings(
        llm_provider="claude",
        claude_model="shared-model",
        openai_model="shared-model",
    )
    assert resolve_provider_for_model("shared-model", shared) == "claude"

    override_prefix = _settings(
        llm_provider="groq",
        groq_model="gpt-4o-mini",
        openai_model=None,
    )
    assert resolve_provider_for_model("gpt-4o-mini", override_prefix) == "groq"


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-sonnet-4-6", "claude"),
        ("CLAUDE-3-5-HAIKU", "claude"),
        ("gpt-4o-mini", "openai"),
        ("GPT-4o", "openai"),
        ("chatgpt-4o-latest", "openai"),
        ("o1", "openai"),
        ("o1-mini", "openai"),
        ("O1.5-preview", "openai"),
        ("o3", "openai"),
        ("o3-mini", "openai"),
        ("O4-MINI", "openai"),
        ("gemini-1.5-flash", "gemini"),
        ("GEMINI-2.0-PRO", "gemini"),
        (DEFAULT_GROQ_MODEL, "groq"),
        (DEFAULT_GROQ_MODEL.upper(), "groq"),
        ("phi4:14b", "ollama"),
        ("qwen2.5:14b", "ollama"),
        ("llama3:8b", "ollama"),
    ],
)
def test_resolve_provider_well_known_patterns_case_insensitive(
    model: str, expected: str
) -> None:
    settings = _settings(
        llm_provider="claude",
        claude_model=None,
        openai_model=None,
        google_model=None,
        groq_model=None,
        ollama_model="unmatched-ollama-default",
    )

    assert resolve_provider_for_model(model, settings) == expected


@pytest.mark.parametrize("model", [None, "", "   ", "my-internal-llm", "o2-custom", "o10-mini"])
def test_resolve_provider_falls_back_to_default_provider_for_blank_or_unknown_models(
    model: str | None,
) -> None:
    settings = _settings(llm_provider="  GROQ  ", groq_model="openai/gpt-oss-120b")

    assert resolve_provider_for_model(model, settings) == "groq"


def test_resolve_provider_uses_claude_when_settings_provider_is_unknown() -> None:
    settings = _settings(llm_provider="custom-unknown", groq_model=None, ollama_model="phi4:14b")

    assert resolve_provider_for_model(None, settings) == "claude"
    assert resolve_provider_for_model("   ", settings) == "claude"
    assert resolve_provider_for_model("my-internal-llm", settings) == "claude"


async def test_groq_503_falls_back_to_ollama_via_fallback_and_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_all_chat_models(
        monkeypatch,
        {
            ("groq", "openai/gpt-oss-120b"): _HttpStatusError(503, "Service Unavailable"),
            ("ollama", "phi4:14b"): ["안녕", "하세요"],
        },
    )
    settings = _settings(
        llm_provider="groq",
        groq_model="openai/gpt-oss-120b",
        groq_api_key="g-key",
        ollama_model="phi4:14b",
        ollama_base_url="http://localhost:11434",
        llm_fallback_chain="phi4:14b",
    )
    provider = build_llm_provider(settings)
    breaker = FakeCircuitBreaker()
    fallback = FallbackService(provider, breaker)
    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(cost_repo, {})
    routing = LlmRoutingService(settings)
    gateway = LlmGatewayService(fallback, cost_tracking, routing)

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="질문")],
        feature="qa",
        tenant="default",
    )
    tokens = [token async for token in gateway.stream(command)]

    assert "".join(tokens) == "안녕하세요"
    assert len(calls) == 2
    assert calls[0][0] == "groq"
    assert calls[0][1]["model"] == "openai/gpt-oss-120b"
    assert calls[0][1]["api_key"] == "g-key"
    assert calls[1][0] == "ollama"
    assert calls[1][1]["model"] == "phi4:14b"
    assert calls[1][1]["base_url"] == "http://localhost:11434"
    assert cost_repo.logs[0].model == "phi4:14b"
    assert cost_repo.logs[0].fallback_used is True
    assert cost_repo.logs[0].attempted_models == ["openai/gpt-oss-120b", "phi4:14b"]


async def test_multi_cloud_three_tier_fallback_claude_to_openai_to_gemini(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_all_chat_models(
        monkeypatch,
        {
            ("claude", "claude-sonnet-4-6"): _HttpStatusError(503, "anthropic down"),
            ("openai", "gpt-4o-mini"): _HttpStatusError(429, "openai rate limited"),
            ("gemini", "gemini-1.5-flash"): ["제미나이", "응답"],
        },
    )
    settings = _settings(
        llm_provider="claude",
        claude_model="claude-sonnet-4-6",
        anthropic_api_key="a-key",
        openai_api_key="o-key",
        google_api_key="gg-key",
        llm_fallback_chain="gpt-4o-mini,gemini-1.5-flash",
    )
    provider = build_llm_provider(settings)
    breaker = FakeCircuitBreaker()
    fallback = FallbackService(provider, breaker)
    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(cost_repo, {})
    routing = LlmRoutingService(settings)
    gateway = LlmGatewayService(fallback, cost_tracking, routing)

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="질문")],
        feature="qa",
        tenant="acme",
    )
    tokens = [token async for token in gateway.stream(command)]

    assert "".join(tokens) == "제미나이응답"
    assert [(provider_name, kwargs["model"]) for provider_name, kwargs in calls] == [
        ("claude", "claude-sonnet-4-6"),
        ("openai", "gpt-4o-mini"),
        ("gemini", "gemini-1.5-flash"),
    ]
    assert cost_repo.logs[0].model == "gemini-1.5-flash"
    assert cost_repo.logs[0].fallback_used is True
    assert cost_repo.logs[0].attempted_models == [
        "claude-sonnet-4-6",
        "gpt-4o-mini",
        "gemini-1.5-flash",
    ]


async def test_five_provider_full_chain_fallback_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_all_chat_models(
        monkeypatch,
        {
            ("claude", "claude-sonnet-4-6"): RuntimeError("claude err"),
            ("openai", "gpt-4o-mini"): RuntimeError("openai err"),
            ("gemini", "gemini-1.5-flash"): RuntimeError("gemini err"),
            ("groq", DEFAULT_GROQ_MODEL): RuntimeError("groq err"),
            ("ollama", "phi4:14b"): ["최종", "폴백"],
        },
    )
    settings = _settings(
        llm_provider="claude",
        claude_model="claude-sonnet-4-6",
        groq_model=None,
        ollama_model="phi4:14b",
        llm_fallback_chain=f"gpt-4o-mini,gemini-1.5-flash,{DEFAULT_GROQ_MODEL},phi4:14b",
    )
    provider = build_llm_provider(settings)
    fallback = FallbackService(provider, FakeCircuitBreaker())
    routing = LlmRoutingService(settings)

    chunks = [
        chunk
        async for chunk in fallback.stream_with_fallback(
            [LlmMessage(role="user", content="hi")],
            routing.resolve_chain(),
        )
    ]

    assert "".join(c.token or "" for c in chunks) == "최종폴백"
    assert [(provider_name, kwargs["model"]) for provider_name, kwargs in calls] == [
        ("claude", "claude-sonnet-4-6"),
        ("openai", "gpt-4o-mini"),
        ("gemini", "gemini-1.5-flash"),
        ("groq", DEFAULT_GROQ_MODEL),
        ("ollama", "phi4:14b"),
    ]


async def test_build_llm_provider_boundary_options_and_unknown_provider_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls = _patch_all_chat_models(
        monkeypatch,
        {
            ("groq", "openai/gpt-oss-120b"): ["groq-default"],
            ("groq", "my-internal-llm"): ["groq-custom"],
            ("claude", DEFAULT_CLAUDE_MODEL): ["claude-default"],
            ("claude", "my-internal-llm"): ["claude-custom"],
        },
    )
    groq_settings = _settings(llm_provider="groq", groq_model="openai/gpt-oss-120b")
    groq_provider = build_llm_provider(groq_settings)

    assert await groq_provider.chat([LlmMessage(role="user", content="hi")], options=None) == (
        "groq-default"
    )
    blank_tokens = [
        t
        async for t in groq_provider.stream(
            [LlmMessage(role="user", content="hi")], options=LlmOptions(model="   ")
        )
    ]
    assert "".join(blank_tokens) == "groq-default"

    custom_answer = await groq_provider.chat(
        [LlmMessage(role="user", content="hi")],
        options=LlmOptions(model="my-internal-llm", temperature=0.2, max_tokens=128),
    )
    assert custom_answer == "groq-custom"

    with caplog.at_level(logging.WARNING):
        unknown_settings = _settings(llm_provider="custom-unknown", claude_model=None)
        unknown_provider = build_llm_provider(unknown_settings)

    assert any("custom-unknown" in record.getMessage() for record in caplog.records)
    assert await unknown_provider.chat([LlmMessage(role="user", content="hi")], options=None) == (
        "claude-default"
    )
    assert (
        await unknown_provider.chat(
            [LlmMessage(role="user", content="hi")],
            options=LlmOptions(model="my-internal-llm"),
        )
        == "claude-custom"
    )

    assert [(provider_name, kwargs["model"]) for provider_name, kwargs in calls] == [
        ("groq", "openai/gpt-oss-120b"),
        ("groq", "openai/gpt-oss-120b"),
        ("groq", "my-internal-llm"),
        ("claude", DEFAULT_CLAUDE_MODEL),
        ("claude", "my-internal-llm"),
    ]
    assert calls[2][1]["temperature"] == 0.2
    assert calls[2][1]["max_tokens"] == 128
