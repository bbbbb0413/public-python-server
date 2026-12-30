import asyncio
import logging
import threading
import time
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest

from ai_service.core.config import Settings
from ai_service.llm_gateway.application.cost_tracking_service import CostTrackingService
from ai_service.llm_gateway.application.fallback_service import (
    AllFallbacksFailedError,
    FallbackService,
    PartialStreamFailedError,
)
from ai_service.llm_gateway.application.langsmith_tracing_service import (
    LangSmithTracingService,
    LlmRunParams,
)
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.application.llm_routing_service import (
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_GROQ_MODEL,
    LlmRoutingService,
)
from ai_service.llm_gateway.infrastructure.providers import factory as provider_factory
from ai_service.llm_gateway.infrastructure.providers.factory import (
    SUPPORTED_PROVIDERS,
    build_llm_provider,
    resolve_provider_for_model,
)
from ai_service.llm_gateway.schemas import GatewayCallCommand, LlmMessage, LlmOptions
from tests.unit.llm_gateway.fakes import (
    FakeCircuitBreaker,
    FakeLlmCostLogRepository,
    FakeLlmProvider,
)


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
        behaviors: dict[tuple[str, str], list[str | Exception] | Exception],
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
        parts: list[str] = []
        for item in behavior:
            if isinstance(item, Exception):
                raise item
            parts.append(item)
        return SimpleNamespace(content="".join(parts))

    async def astream(self, messages: Any) -> AsyncIterator[SimpleNamespace]:
        model = str(self._kwargs["model"])
        behavior = self._behaviors.get((self._provider, model), ["ok"])
        if isinstance(behavior, Exception):
            raise behavior
        for item in behavior:
            if isinstance(item, Exception):
                raise item
            yield SimpleNamespace(content=item)


def _patch_all_chat_models(
    monkeypatch: pytest.MonkeyPatch,
    behaviors: dict[tuple[str, str], list[str | Exception] | Exception],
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


class _RecordingLangSmithClient:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.updated: list[dict[str, Any]] = []

    def create_run(self, **kwargs: Any) -> None:
        self.created.append(kwargs)

    def update_run(self, run_id: str, **kwargs: Any) -> None:
        self.updated.append({"run_id": run_id, **kwargs})


# --- AC1: Groq 503/429 및 서킷 오픈 시 Ollama 이종 프로바이더 폴백 ---


async def test_ac1_groq_503_falls_back_to_ollama_via_fallback_service_with_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_all_chat_models(
        monkeypatch,
        {
            ("groq", "openai/gpt-oss-120b"): _HttpStatusError(503, "Service Unavailable"),
            ("ollama", "phi4:14b"): ["로컬", "응답"],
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
    routing = LlmRoutingService(settings)

    options = LlmOptions(temperature=0.3, max_tokens=256)
    chunks = [
        chunk
        async for chunk in fallback.stream_with_fallback(
            [LlmMessage(role="user", content="질문")],
            routing.resolve_chain(),
            options=options,
        )
    ]

    assert "".join(c.token or "" for c in chunks) == "로컬응답"
    assert chunks[-1].model == "phi4:14b"
    assert chunks[-1].attempted == ("openai/gpt-oss-120b", "phi4:14b")
    assert len(calls) == 2
    assert calls[0] == (
        "groq",
        {
            "api_key": "g-key",
            "model": "openai/gpt-oss-120b",
            "temperature": 0.3,
            "max_tokens": 256,
        },
    )
    assert calls[1] == (
        "ollama",
        {
            "base_url": "http://localhost:11434",
            "model": "phi4:14b",
            "temperature": 0.3,
            "max_tokens": 256,
        },
    )
    assert breaker.failures == ["openai/gpt-oss-120b"]
    assert breaker.successes == ["phi4:14b"]


async def test_ac1_groq_429_and_open_circuit_dispatches_directly_to_ollama(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_all_chat_models(
        monkeypatch,
        {
            ("groq", "openai/gpt-oss-120b"): _HttpStatusError(429, "Too Many Requests"),
            ("ollama", "phi4:14b"): ["폴백", "성공"],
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
    routing = LlmRoutingService(settings)

    first_chunks = [
        chunk
        async for chunk in fallback.stream_with_fallback(
            [LlmMessage(role="user", content="질문 1")],
            routing.resolve_chain(),
        )
    ]
    assert "".join(c.token or "" for c in first_chunks) == "폴백성공"
    assert [(p, kw["model"]) for p, kw in calls] == [
        ("groq", "openai/gpt-oss-120b"),
        ("ollama", "phi4:14b"),
    ]
    assert breaker.failures == ["openai/gpt-oss-120b"]

    calls.clear()
    breaker.blocked.add("openai/gpt-oss-120b")
    second_chunks = [
        chunk
        async for chunk in fallback.stream_with_fallback(
            [LlmMessage(role="user", content="질문 2")],
            routing.resolve_chain(),
        )
    ]

    assert "".join(c.token or "" for c in second_chunks) == "폴백성공"
    assert len(calls) == 1
    assert calls[0][0] == "ollama"
    assert calls[0][1]["model"] == "phi4:14b"
    assert calls[0][1]["base_url"] == "http://localhost:11434"
    assert breaker.successes == ["phi4:14b", "phi4:14b"]


async def test_ac1_gateway_stream_groq_to_ollama_records_fallback_model_in_cost_and_langsmith(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_all_chat_models(
        monkeypatch,
        {
            ("groq", "openai/gpt-oss-120b"): _HttpStatusError(503, "upstream 503"),
            ("ollama", "phi4:14b"): ["폴백", "답변"],
        },
    )
    settings = _settings(
        llm_provider="groq",
        groq_model="openai/gpt-oss-120b",
        ollama_model="phi4:14b",
        llm_fallback_chain="phi4:14b",
        langsmith_tracing=True,
        langsmith_api_key="ls-key",
        langsmith_project="spec-148",
    )
    ls_client = _RecordingLangSmithClient()
    tracing = LangSmithTracingService(settings, client_factory=lambda _: ls_client)
    provider = build_llm_provider(settings)
    cost_repo = FakeLlmCostLogRepository()
    gateway = LlmGatewayService(
        FallbackService(provider, FakeCircuitBreaker()),
        CostTrackingService(cost_repo, {}),
        LlmRoutingService(settings),
        langsmith_tracing=tracing,
    )

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="근거 질문")],
        feature="rag-answer",
        tenant="tenant-alpha",
    )
    tokens = [token async for token in gateway.stream(command)]
    await gateway.wait_background_tasks()

    assert "".join(tokens) == "폴백답변"
    assert cost_repo.logs[0].model == "phi4:14b"
    assert cost_repo.logs[0].fallback_used is True
    assert len(ls_client.created) == 1
    assert ls_client.created[0]["project_name"] == "spec-148"
    assert ls_client.created[0]["tags"] == ["feature:rag-answer", "tenant:tenant-alpha"]
    assert ls_client.created[0]["extra"] == {
        "metadata": {
            "feature": "rag-answer",
            "tenant": "tenant-alpha",
            "model": "phi4:14b",
        }
    }
    assert ls_client.updated[0]["outputs"]["model"] == "phi4:14b"
    assert ls_client.updated[0]["outputs"]["answer"] == "폴백답변"
    assert gateway._background_tasks == set()


async def test_ac1_gateway_preferred_model_cross_provider_override_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_all_chat_models(
        monkeypatch,
        {
            ("openai", "gpt-4o-mini"): _HttpStatusError(503, "openai down"),
            ("groq", "openai/gpt-oss-120b"): _HttpStatusError(429, "groq limited"),
            ("ollama", "phi4:14b"): ["최종", "로컬"],
        },
    )
    settings = _settings(
        llm_provider="groq",
        groq_model="openai/gpt-oss-120b",
        ollama_model="phi4:14b",
        llm_fallback_chain="phi4:14b",
    )
    provider = build_llm_provider(settings)
    cost_repo = FakeLlmCostLogRepository()
    gateway = LlmGatewayService(
        FallbackService(provider, FakeCircuitBreaker()),
        CostTrackingService(cost_repo, {}),
        LlmRoutingService(settings),
    )

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="질문")],
        feature="critique",
        tenant="default",
        preferred_model="gpt-4o-mini",
    )
    tokens = [token async for token in gateway.stream(command)]

    assert "".join(tokens) == "최종로컬"
    assert [(p, kw["model"]) for p, kw in calls] == [
        ("openai", "gpt-4o-mini"),
        ("groq", "openai/gpt-oss-120b"),
        ("ollama", "phi4:14b"),
    ]
    assert cost_repo.logs[0].model == "phi4:14b"
    assert cost_repo.logs[0].fallback_used is True


async def test_ac1_partial_stream_failure_does_not_fallback_to_ollama_or_schedule_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_all_chat_models(
        monkeypatch,
        {
            ("groq", "openai/gpt-oss-120b"): ["부분", RuntimeError("stream reset")],
            ("ollama", "phi4:14b"): ["오염응답"],
        },
    )
    settings = _settings(
        llm_provider="groq",
        groq_model="openai/gpt-oss-120b",
        ollama_model="phi4:14b",
        llm_fallback_chain="phi4:14b",
        langsmith_tracing=True,
        langsmith_api_key="ls-key",
    )
    ls_client = _RecordingLangSmithClient()
    tracing = LangSmithTracingService(settings, client_factory=lambda _: ls_client)
    provider = build_llm_provider(settings)
    cost_repo = FakeLlmCostLogRepository()
    gateway = LlmGatewayService(
        FallbackService(provider, FakeCircuitBreaker()),
        CostTrackingService(cost_repo, {}),
        LlmRoutingService(settings),
        langsmith_tracing=tracing,
    )

    received: list[str] = []
    with pytest.raises(PartialStreamFailedError) as exc_info:
        async for token in gateway.stream(
            GatewayCallCommand(
                messages=[LlmMessage(role="user", content="hi")],
                feature="qa",
                tenant="default",
            )
        ):
            received.append(token)

    await gateway.wait_background_tasks()

    assert received == ["부분"]
    assert exc_info.value.model == "openai/gpt-oss-120b"
    assert [(p, kw["model"]) for p, kw in calls] == [("groq", "openai/gpt-oss-120b")]
    assert cost_repo.logs == []
    assert ls_client.created == []
    assert gateway._background_tasks == set()


# --- AC2: 다중 클라우드 3단 폴백 (Claude -> OpenAI -> Gemini) ---


async def test_ac2_claude_to_openai_to_gemini_fallback_passes_provider_credentials_and_records_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_all_chat_models(
        monkeypatch,
        {
            ("claude", "claude-sonnet-4-6"): _HttpStatusError(503, "anthropic down"),
            ("openai", "gpt-4o-mini"): _HttpStatusError(429, "openai 429"),
            ("gemini", "gemini-1.5-flash"): ["최종", "제미나이"],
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
    cost_repo = FakeLlmCostLogRepository()
    gateway = LlmGatewayService(
        FallbackService(provider, breaker),
        CostTrackingService(cost_repo, {}),
        LlmRoutingService(settings),
    )

    tokens = [
        token
        async for token in gateway.stream(
            GatewayCallCommand(
                messages=[LlmMessage(role="user", content="질문")],
                feature="qa",
                tenant="acme",
            )
        )
    ]

    assert "".join(tokens) == "최종제미나이"
    assert calls == [
        ("claude", {"api_key": "a-key", "model": "claude-sonnet-4-6"}),
        ("openai", {"api_key": "o-key", "model": "gpt-4o-mini"}),
        ("gemini", {"google_api_key": "gg-key", "model": "gemini-1.5-flash"}),
    ]
    assert breaker.failures == ["claude-sonnet-4-6", "gpt-4o-mini"]
    assert breaker.successes == ["gemini-1.5-flash"]
    assert cost_repo.logs[0].model == "gemini-1.5-flash"
    assert cost_repo.logs[0].fallback_used is True
    assert cost_repo.logs[0].attempted_models == [
        "claude-sonnet-4-6",
        "gpt-4o-mini",
        "gemini-1.5-flash",
    ]


async def test_ac2_non_transient_401_on_primary_falls_back_without_tripping_breaker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_all_chat_models(
        monkeypatch,
        {
            ("claude", "claude-sonnet-4-6"): _HttpStatusError(401, "invalid api key"),
            ("openai", "gpt-4o-mini"): ["오픈에이아이"],
        },
    )
    settings = _settings(
        llm_provider="claude",
        claude_model="claude-sonnet-4-6",
        llm_fallback_chain="gpt-4o-mini,gemini-1.5-flash",
    )
    provider = build_llm_provider(settings)
    breaker = FakeCircuitBreaker()
    cost_repo = FakeLlmCostLogRepository()
    gateway = LlmGatewayService(
        FallbackService(provider, breaker),
        CostTrackingService(cost_repo, {}),
        LlmRoutingService(settings),
    )

    tokens = [
        token
        async for token in gateway.stream(
            GatewayCallCommand(
                messages=[LlmMessage(role="user", content="질문")],
                feature="qa",
                tenant="default",
            )
        )
    ]

    assert "".join(tokens) == "오픈에이아이"
    assert [(p, kw["model"]) for p, kw in calls] == [
        ("claude", "claude-sonnet-4-6"),
        ("openai", "gpt-4o-mini"),
    ]
    assert breaker.failures == []
    assert breaker.successes == ["gpt-4o-mini"]
    assert cost_repo.logs[0].fallback_used is True


async def test_ac2_all_providers_fail_raises_all_fallbacks_failed_without_cost_or_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_all_chat_models(
        monkeypatch,
        {
            ("claude", "claude-sonnet-4-6"): _HttpStatusError(503, "claude down"),
            ("openai", "gpt-4o-mini"): _HttpStatusError(503, "openai down"),
            ("gemini", "gemini-1.5-flash"): _HttpStatusError(503, "gemini down"),
        },
    )
    settings = _settings(
        llm_provider="claude",
        claude_model="claude-sonnet-4-6",
        llm_fallback_chain="gpt-4o-mini,gemini-1.5-flash",
        langsmith_tracing=True,
        langsmith_api_key="ls-key",
    )
    ls_client = _RecordingLangSmithClient()
    tracing = LangSmithTracingService(settings, client_factory=lambda _: ls_client)
    provider = build_llm_provider(settings)
    cost_repo = FakeLlmCostLogRepository()
    gateway = LlmGatewayService(
        FallbackService(provider, FakeCircuitBreaker()),
        CostTrackingService(cost_repo, {}),
        LlmRoutingService(settings),
        langsmith_tracing=tracing,
    )

    with pytest.raises(AllFallbacksFailedError) as exc_info:
        async for _ in gateway.stream(
            GatewayCallCommand(
                messages=[LlmMessage(role="user", content="hi")],
                feature="qa",
                tenant="default",
            )
        ):
            pass

    await gateway.wait_background_tasks()

    assert exc_info.value.attempted == [
        "claude-sonnet-4-6",
        "gpt-4o-mini",
        "gemini-1.5-flash",
    ]
    assert cost_repo.logs == []
    assert ls_client.created == []
    assert gateway._background_tasks == set()


# --- AC3: 모델 판정 및 프로바이더 팩토리 경계 케이스 ---


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("o1", "openai"),
        ("o1-mini", "openai"),
        ("o1.5", "openai"),
        ("o3", "openai"),
        ("o3-mini", "openai"),
        ("o4-mini", "openai"),
        ("O4.1-PREVIEW", "openai"),
        ("o2", "groq"),
        ("o2-mini", "groq"),
        ("o5-mini", "groq"),
        ("o10-mini", "groq"),
        ("o1a", "groq"),
        ("gpt", "groq"),
        ("chatgpt", "groq"),
        (f"{DEFAULT_GROQ_MODEL}-v2", "groq"),
        ("claude:latest", "claude"),
        ("gpt-4o:v1", "openai"),
        ("gemini:pro", "gemini"),
        ("myorg/model:v1", "ollama"),
    ],
)
def test_ac3_resolve_provider_pattern_boundaries_and_order(model: str, expected: str) -> None:
    settings = _settings(
        llm_provider="groq",
        groq_model="custom-groq",
        ollama_model="unmatched-ollama",
        openai_model=None,
        google_model=None,
        claude_model=None,
    )

    assert resolve_provider_for_model(model, settings) == expected


def test_ac3_resolve_provider_configured_model_beats_prefix_and_colon_rules() -> None:
    settings = _settings(
        llm_provider="groq",
        groq_model="qwen2.5:14b",
        ollama_model="qwen2.5:14b",
        openai_model="claude-proxy",
        google_model="gpt-4o-proxy",
        claude_model="gemini-proxy",
    )

    assert resolve_provider_for_model("qwen2.5:14b", settings) == "groq"
    assert resolve_provider_for_model("claude-proxy", settings) == "openai"
    assert resolve_provider_for_model("gpt-4o-proxy", settings) == "gemini"
    assert resolve_provider_for_model("gemini-proxy", settings) == "claude"


@pytest.mark.parametrize("raw_provider", ["", "   ", "custom-unknown"])
async def test_ac3_unknown_or_blank_llm_provider_warns_and_falls_back_to_claude(
    raw_provider: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls = _patch_all_chat_models(
        monkeypatch,
        {
            ("claude", DEFAULT_CLAUDE_MODEL): ["claude-default"],
            ("claude", "my-internal-llm"): ["claude-custom"],
        },
    )

    with caplog.at_level(logging.WARNING):
        provider = build_llm_provider(
            _settings(llm_provider=raw_provider, claude_model=None, groq_model=None)
        )

    assert any("기본 프로바이더 'claude'로 폴백" in r.getMessage() for r in caplog.records)
    assert await provider.chat([LlmMessage(role="user", content="hi")], options=None) == (
        "claude-default"
    )
    blank_tokens = [
        t
        async for t in provider.stream(
            [LlmMessage(role="user", content="hi")], options=LlmOptions(model="   ")
        )
    ]
    assert "".join(blank_tokens) == "claude-default"
    assert (
        await provider.chat(
            [LlmMessage(role="user", content="hi")],
            options=LlmOptions(model="my-internal-llm"),
        )
        == "claude-custom"
    )
    assert [(p, kw["model"]) for p, kw in calls] == [
        ("claude", DEFAULT_CLAUDE_MODEL),
        ("claude", DEFAULT_CLAUDE_MODEL),
        ("claude", "my-internal-llm"),
    ]


async def test_ac3_uppercase_padded_valid_provider_does_not_warn_and_trims_model(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls = _patch_all_chat_models(
        monkeypatch,
        {
            ("groq", "openai/gpt-oss-120b"): ["groq-ok"],
            ("ollama", "phi4:14b"): ["ollama-ok"],
        },
    )

    with caplog.at_level(logging.WARNING):
        provider = build_llm_provider(
            _settings(llm_provider="  GROQ  ", groq_model="  openai/gpt-oss-120b  ")
        )

    assert caplog.records == []
    assert await provider.chat([LlmMessage(role="user", content="hi")], options=None) == "groq-ok"
    assert (
        await provider.chat(
            [LlmMessage(role="user", content="hi")],
            options=LlmOptions(model="  phi4:14b  "),
        )
        == "ollama-ok"
    )
    assert [(p, kw["model"]) for p, kw in calls] == [
        ("groq", "openai/gpt-oss-120b"),
        ("ollama", "phi4:14b"),
    ]


def test_ac3_factory_exports_and_internal_factory_signatures_preserved() -> None:
    assert set(provider_factory.__all__) == {
        "SUPPORTED_PROVIDERS",
        "build_llm_provider",
        "resolve_provider_for_model",
    }
    assert SUPPORTED_PROVIDERS == ("openai", "gemini", "groq", "ollama", "claude")

    settings = _settings()
    for internal_factory in (
        provider_factory._openai_factory,
        provider_factory._gemini_factory,
        provider_factory._groq_factory,
        provider_factory._ollama_factory,
        provider_factory._claude_factory,
    ):
        assert callable(internal_factory(settings))


# --- AC4: LangSmith 워커 스레드 비블로킹 실행, 메타데이터 전달, 취소 전파 ---


async def test_ac4_slow_sync_create_and_update_run_offloaded_to_worker_thread_with_metadata() -> (
    None
):
    settings = Settings(
        langsmith_tracing=True,
        langsmith_api_key="ls-key",
        langsmith_project="qa-proj",
    )
    main_thread = threading.current_thread()
    thread_records: list[tuple[str, threading.Thread]] = []
    timeline: list[str] = []

    class SlowClient(_RecordingLangSmithClient):
        def create_run(self, **kwargs: Any) -> None:
            thread_records.append(("create_run", threading.current_thread()))
            time.sleep(0.06)
            super().create_run(**kwargs)
            timeline.append("create_run_done")

        def update_run(self, run_id: str, **kwargs: Any) -> None:
            thread_records.append(("update_run", threading.current_thread()))
            time.sleep(0.06)
            super().update_run(run_id, **kwargs)
            timeline.append("update_run_done")

    client = SlowClient()

    def factory(api_key: str) -> SlowClient:
        assert api_key == "ls-key"
        thread_records.append(("factory", threading.current_thread()))
        return client

    service = LangSmithTracingService(settings, client_factory=factory)
    params = LlmRunParams(
        name="llm-gateway",
        messages=[{"role": "user", "content": "hello"}],
        answer="world",
        model="phi4:14b",
        completion_tokens=2,
        feature="rag-qa",
        tenant="tenant-99",
        start_time=100.0,
        end_time=101.5,
    )

    async def concurrent_stream_tick() -> None:
        await asyncio.sleep(0.01)
        timeline.append("tick_1")
        await asyncio.sleep(0.01)
        timeline.append("tick_2")

    await asyncio.gather(service.log_llm_run(params), concurrent_stream_tick())

    assert [stage for stage, _ in thread_records] == ["factory", "create_run", "update_run"]
    assert all(thread is not main_thread for _, thread in thread_records)
    assert timeline.index("tick_2") < timeline.index("create_run_done")
    assert timeline.index("create_run_done") < timeline.index("update_run_done")

    assert len(client.created) == 1
    created = client.created[0]
    assert created["name"] == "llm-gateway"
    assert created["run_type"] == "llm"
    assert created["inputs"] == {"messages": [{"role": "user", "content": "hello"}]}
    assert created["start_time"] == 100.0
    assert created["project_name"] == "qa-proj"
    assert created["tags"] == ["feature:rag-qa", "tenant:tenant-99"]
    assert created["extra"] == {
        "metadata": {
            "feature": "rag-qa",
            "tenant": "tenant-99",
            "model": "phi4:14b",
        }
    }
    assert len(client.updated) == 1
    assert client.updated[0] == {
        "run_id": created["id"],
        "outputs": {
            "answer": "world",
            "model": "phi4:14b",
            "completion_tokens": 2,
        },
        "end_time": 101.5,
    }


async def test_ac4_real_task_cancellation_propagates_cancelled_error_without_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    started = threading.Event()
    release = threading.Event()

    class BlockingClient(_RecordingLangSmithClient):
        def create_run(self, **kwargs: Any) -> None:
            started.set()
            release.wait(timeout=2.0)
            super().create_run(**kwargs)

    service = LangSmithTracingService(
        Settings(langsmith_tracing=True, langsmith_api_key="ls-key"),
        client_factory=lambda _: BlockingClient(),
    )
    params = LlmRunParams(
        name="llm-gateway",
        messages=[{"role": "user", "content": "hi"}],
        answer="ok",
        model="phi4:14b",
        completion_tokens=1,
        feature="qa",
        tenant="default",
        start_time=0.0,
        end_time=1.0,
    )

    with caplog.at_level(logging.WARNING):
        task = asyncio.create_task(service.log_llm_run(params))
        while not started.is_set():
            await asyncio.sleep(0.005)
        task.cancel()
        release.set()

        with pytest.raises(asyncio.CancelledError):
            await task

    assert caplog.records == []


# --- AC5: LangSmith 비활성·오류 격리 및 백그라운드 태스크 수명주기 ---


@pytest.mark.parametrize(
    ("enabled", "api_key"),
    [
        (False, "ls-key"),
        (True, None),
        (True, ""),
    ],
)
async def test_ac5_disabled_tracing_variants_skip_client_and_clean_background_tasks(
    enabled: bool,
    api_key: str | None,
) -> None:
    called = False

    def should_not_be_called(_: str) -> _RecordingLangSmithClient:
        nonlocal called
        called = True
        return _RecordingLangSmithClient()

    tracing = LangSmithTracingService(
        Settings(langsmith_tracing=enabled, langsmith_api_key=api_key),
        client_factory=should_not_be_called,
    )
    gateway = LlmGatewayService(
        FallbackService(FakeLlmProvider({"primary": ["정상", "출력"]}), FakeCircuitBreaker()),
        CostTrackingService(FakeLlmCostLogRepository(), {}),
        LlmRoutingService(Settings(llm_provider="ollama", ollama_model="primary")),
        langsmith_tracing=tracing,
    )

    tokens = [
        token
        async for token in gateway.stream(
            GatewayCallCommand(
                messages=[LlmMessage(role="user", content="hi")],
                feature="qa",
                tenant="default",
            )
        )
    ]
    await gateway.wait_background_tasks()

    assert "".join(tokens) == "정상출력"
    assert called is False
    assert gateway._background_tasks == set()


@pytest.mark.parametrize("failure_stage", ["factory", "create_run", "update_run"])
async def test_ac5_langsmith_errors_at_every_stage_are_isolated_and_cleaned_up(
    failure_stage: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class StageFailingClient:
        def create_run(self, **kwargs: Any) -> None:
            if failure_stage == "create_run":
                raise ConnectionError("create_run failed")

        def update_run(self, run_id: str, **kwargs: Any) -> None:
            if failure_stage == "update_run":
                raise TimeoutError("update_run timed out")

    def factory(_: str) -> StageFailingClient:
        if failure_stage == "factory":
            raise ConnectionError("client init failed")
        return StageFailingClient()

    tracing = LangSmithTracingService(
        Settings(langsmith_tracing=True, langsmith_api_key="ls-key"),
        client_factory=factory,
    )
    cost_repo = FakeLlmCostLogRepository()
    gateway = LlmGatewayService(
        FallbackService(FakeLlmProvider({"primary": ["안정", "응답"]}), FakeCircuitBreaker()),
        CostTrackingService(cost_repo, {}),
        LlmRoutingService(Settings(llm_provider="ollama", ollama_model="primary")),
        langsmith_tracing=tracing,
    )

    with caplog.at_level(logging.WARNING):
        tokens = [
            token
            async for token in gateway.stream(
                GatewayCallCommand(
                    messages=[LlmMessage(role="user", content="hi")],
                    feature="qa",
                    tenant="default",
                )
            )
        ]
        await gateway.wait_background_tasks()

    assert "".join(tokens) == "안정응답"
    assert len(cost_repo.logs) == 1
    assert gateway._background_tasks == set()
    assert any("LangSmith 기록 실패" in r.getMessage() for r in caplog.records)


async def test_ac5_done_callback_auto_discards_without_calling_wait_background_tasks() -> None:
    release = asyncio.Event()

    class ControlledTracing:
        async def log_llm_run(self, params: LlmRunParams) -> None:
            await release.wait()

    gateway = LlmGatewayService(
        FallbackService(FakeLlmProvider({"primary": ["ok"]}), FakeCircuitBreaker()),
        CostTrackingService(FakeLlmCostLogRepository(), {}),
        LlmRoutingService(Settings(llm_provider="ollama", ollama_model="primary")),
        langsmith_tracing=ControlledTracing(),  # type: ignore[arg-type]
    )

    tokens = [
        token
        async for token in gateway.stream(
            GatewayCallCommand(
                messages=[LlmMessage(role="user", content="hi")],
                feature="qa",
                tenant="default",
            )
        )
    ]

    assert "".join(tokens) == "ok"
    assert len(gateway._background_tasks) == 1

    release.set()
    for _ in range(5):
        await asyncio.sleep(0)
        if not gateway._background_tasks:
            break

    assert gateway._background_tasks == set()


async def test_ac5_concurrent_streams_track_and_cleanup_tasks_even_on_unexpected_error() -> None:
    first_release = asyncio.Event()
    second_release = asyncio.Event()
    completed: list[str] = []

    class MixedTracing:
        async def log_llm_run(self, params: LlmRunParams) -> None:
            if params.feature == "first":
                await first_release.wait()
                completed.append("first")
            elif params.feature == "second":
                await second_release.wait()
                raise RuntimeError("unexpected tracing bug")

    gateway = LlmGatewayService(
        FallbackService(FakeLlmProvider({"primary": ["ok"]}), FakeCircuitBreaker()),
        CostTrackingService(FakeLlmCostLogRepository(), {}),
        LlmRoutingService(Settings(llm_provider="ollama", ollama_model="primary")),
        langsmith_tracing=MixedTracing(),  # type: ignore[arg-type]
    )

    _ = [
        t
        async for t in gateway.stream(
            GatewayCallCommand(
                messages=[LlmMessage(role="user", content="1")],
                feature="first",
                tenant="t1",
            )
        )
    ]
    _ = [
        t
        async for t in gateway.stream(
            GatewayCallCommand(
                messages=[LlmMessage(role="user", content="2")],
                feature="second",
                tenant="t2",
            )
        )
    ]

    assert len(gateway._background_tasks) == 2

    first_release.set()
    for _ in range(5):
        await asyncio.sleep(0)
        if len(gateway._background_tasks) == 1:
            break
    assert len(gateway._background_tasks) == 1
    assert completed == ["first"]

    second_release.set()
    await gateway.wait_background_tasks()

    assert gateway._background_tasks == set()
