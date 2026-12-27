import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from ai_service.core.config import Settings, get_settings
from ai_service.llm_gateway import circuit_breaker as cb_module
from ai_service.llm_gateway.application.cost_tracking_service import CostTrackingService
from ai_service.llm_gateway.application.fallback_service import (
    FallbackService,
    PartialStreamFailedError,
    StreamChunk,
)
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.application.llm_routing_service import (
    DEFAULT_CHAIN,
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_OPENAI_MODEL,
    LlmRoutingService,
)
from ai_service.llm_gateway.circuit_breaker import (
    FAILURE_THRESHOLD,
    RESET_TIMEOUT_MS,
    CircuitBreakerAdapter,
)
from ai_service.llm_gateway.dependencies import get_circuit_breaker
from ai_service.llm_gateway.infrastructure.providers import factory as provider_factory
from ai_service.llm_gateway.schemas import GatewayCallCommand, LlmMessage, LlmOptions
from ai_service.main import app
from tests.unit.llm_gateway.fakes import (
    FakeCircuitBreaker,
    FakeLlmCostLogRepository,
    FakeLlmProvider,
)


class _HttpStatusError(Exception):
    def __init__(self, message: str, *, status_code: object = None, code: object = None) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code


class _ResponseHttpError(Exception):
    def __init__(self, message: str, status_code: object) -> None:
        super().__init__(message)
        self.response = SimpleNamespace(status_code=status_code)


class _ValueErrorWithStatus(ValueError):
    def __init__(self, message: str, status_code: object) -> None:
        super().__init__(message)
        self.status_code = status_code


class _FullOutageBreaker(FakeCircuitBreaker):
    async def can_call(self, model: str) -> bool:
        raise ConnectionError(f"redis down on can_call({model})")

    async def record_success(self, model: str) -> None:
        raise ConnectionError(f"redis down on record_success({model})")

    async def record_failure(self, model: str) -> None:
        raise ConnectionError(f"redis down on record_failure({model})")


def _build_in_memory_redis() -> tuple[AsyncMock, dict[str, dict[str, str]]]:
    store: dict[str, dict[str, str]] = {}

    async def fake_hgetall(key: str) -> dict[str, str]:
        return dict(store.get(key, {}))

    async def fake_hset(key: str, mapping: dict[str, str]) -> None:
        store[key] = dict(mapping)

    redis_client = AsyncMock()
    redis_client.hgetall.side_effect = fake_hgetall
    redis_client.hset.side_effect = fake_hset
    return redis_client, store


def _wrap_cause_chain(inner: Exception, depth: int) -> Exception:
    current: Exception = inner
    for i in range(depth):
        outer = RuntimeError(f"wrapper-{i}")
        outer.__cause__ = current
        current = outer
    return current


@pytest.fixture(autouse=True)
def _clear_app_overrides():
    yield
    app.dependency_overrides.clear()


# --- AC1: CircuitBreakerAdapter Redis 쓰기 Fail-Open 보호 및 CancelledError 전파 ---


@pytest.mark.parametrize("failing_method", ["hset", "expire"])
async def test_ac1_can_call_logs_error_and_fails_open_on_redis_write_failure(
    failing_method: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    opened_at = 1_000_000
    monkeypatch.setattr(cb_module, "_now_ms", lambda: opened_at + RESET_TIMEOUT_MS)

    redis_client = AsyncMock()
    redis_client.hgetall.return_value = {
        "status": "open",
        "failureCount": str(FAILURE_THRESHOLD),
        "openedAt": str(opened_at),
    }
    getattr(redis_client, failing_method).side_effect = ConnectionError(
        f"redis {failing_method} down"
    )
    adapter = CircuitBreakerAdapter(redis_client)

    with caplog.at_level(logging.ERROR):
        allowed = await adapter.can_call("model-a")

    assert allowed is True
    assert any(
        "Circuit Breaker 상태 저장 실패" in rec.message and "model-a" in rec.message
        for rec in caplog.records
    )


@pytest.mark.parametrize("method_name", ["record_success", "record_failure"])
async def test_ac1_record_methods_fail_open_when_both_read_and_write_fail(
    method_name: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    redis_client = AsyncMock()
    redis_client.hgetall.side_effect = ConnectionError("redis read down")
    redis_client.hset.side_effect = ConnectionError("redis write down")
    adapter = CircuitBreakerAdapter(redis_client)

    with caplog.at_level(logging.ERROR):
        await getattr(adapter, method_name)("model-a")

    messages = [rec.message for rec in caplog.records]
    assert any("Circuit Breaker 상태 로드 실패" in msg for msg in messages)
    assert any("Circuit Breaker 상태 저장 실패" in msg for msg in messages)


@pytest.mark.parametrize("failing_method", ["hset", "expire"])
async def test_ac1_can_call_propagates_cancelled_error_on_redis_write(
    failing_method: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened_at = 1_000_000
    monkeypatch.setattr(cb_module, "_now_ms", lambda: opened_at + RESET_TIMEOUT_MS)

    redis_client = AsyncMock()
    redis_client.hgetall.return_value = {
        "status": "open",
        "failureCount": str(FAILURE_THRESHOLD),
        "openedAt": str(opened_at),
    }
    getattr(redis_client, failing_method).side_effect = asyncio.CancelledError()
    adapter = CircuitBreakerAdapter(redis_client)

    with pytest.raises(asyncio.CancelledError):
        await adapter.can_call("model-a")


@pytest.mark.parametrize("method_name", ["record_success", "record_failure"])
async def test_ac1_expire_cancelled_error_propagates(method_name: str) -> None:
    redis_client = AsyncMock()
    redis_client.hgetall.return_value = {}
    redis_client.expire.side_effect = asyncio.CancelledError()
    adapter = CircuitBreakerAdapter(redis_client)

    with pytest.raises(asyncio.CancelledError):
        await getattr(adapter, method_name)("model-a")


# --- AC2: 완료 스트림 후 record_success Redis 장애 시 스트림·비용 추적 보존 ---


@pytest.mark.parametrize("failing_method", ["hset", "expire"])
async def test_ac2_gateway_stream_preserves_completed_answer_and_cost_log_on_redis_write_error(
    failing_method: str,
) -> None:
    redis_client = AsyncMock()
    redis_client.hgetall.return_value = {}
    getattr(redis_client, failing_method).side_effect = ConnectionError(
        f"redis {failing_method} failed"
    )
    adapter = CircuitBreakerAdapter(redis_client)

    llm = FakeLlmProvider({"model-a": ["안녕", "하세요"], "model-b": ["대체"]})
    fallback = FallbackService(llm, adapter)
    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(cost_repo, {})
    routing = LlmRoutingService(
        Settings(llm_provider="ollama", ollama_model="model-a", llm_fallback_chain="model-b")
    )
    gateway = LlmGatewayService(fallback, cost_tracking, routing)

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="인사해줘")],
        feature="qa",
        tenant="default",
    )
    tokens = [token async for token in gateway.stream(command)]

    assert tokens == ["안녕", "하세요"]
    assert llm.called_models == ["model-a"]
    assert len(cost_repo.logs) == 1
    assert cost_repo.logs[0].model == "model-a"
    assert cost_repo.logs[0].fallback_used is False


# --- AC3: record_failure 및 Redis 전면 장애 시 폴백 정상 계속 ---


async def test_ac3_fallback_continues_with_real_breaker_adapter_when_redis_write_fails() -> None:
    redis_client = AsyncMock()
    redis_client.hgetall.return_value = {}
    redis_client.hset.side_effect = ConnectionError("redis db3 write timeout")
    adapter = CircuitBreakerAdapter(redis_client)

    llm = FakeLlmProvider({"model-a": RuntimeError("upstream 503"), "model-b": ["폴백", "응답"]})
    service = FallbackService(llm, adapter)
    messages = [LlmMessage(role="user", content="hi")]

    chunks = [
        (chunk.model, chunk.token)
        async for chunk in service.stream_with_fallback(messages, ["model-a", "model-b"])
    ]

    assert chunks == [("model-b", "폴백"), ("model-b", "응답")]
    assert llm.called_models == ["model-a", "model-b"]


async def test_ac3_full_breaker_outage_across_can_call_record_failure_and_record_success() -> None:
    llm = FakeLlmProvider({"model-a": TimeoutError("upstream timeout"), "model-b": ["성공"]})
    breaker = _FullOutageBreaker()
    service = FallbackService(llm, breaker)
    messages = [LlmMessage(role="user", content="hi")]

    chunks = [
        (chunk.model, chunk.token)
        async for chunk in service.stream_with_fallback(messages, ["model-a", "model-b"])
    ]

    assert chunks == [("model-b", "성공")]
    assert llm.called_models == ["model-a", "model-b"]


# --- AC4: 비일시적 오류 서킷 미오염 및 깊이·코드 경계·실제 브레이커 상태 검증 ---


async def test_ac4_error_chain_max_depth_five_boundary() -> None:
    messages = [LlmMessage(role="user", content="hi")]

    # 깊이 5에 있는 400은 탐지되어 서킷 브레이커 미누적
    depth_five_err = _wrap_cause_chain(_HttpStatusError("bad request", status_code=400), depth=5)
    breaker_depth_five = FakeCircuitBreaker()
    service_depth_five = FallbackService(
        FakeLlmProvider({"model-a": depth_five_err, "model-b": ["ok"]}),
        breaker_depth_five,
    )
    res_five = [
        c.token
        async for c in service_depth_five.stream_with_fallback(messages, ["model-a", "model-b"])
    ]
    assert res_five == ["ok"]
    assert breaker_depth_five.failures == []

    # 깊이 6에 있는 400은 최대 탐색 깊이(5) 초과로 미탐지 -> 기본 오류로 서킷 브레이커 누적
    depth_six_err = _wrap_cause_chain(_HttpStatusError("bad request", status_code=400), depth=6)
    breaker_depth_six = FakeCircuitBreaker()
    service_depth_six = FallbackService(
        FakeLlmProvider({"model-a": depth_six_err, "model-b": ["ok"]}),
        breaker_depth_six,
    )
    res_six = [
        c.token
        async for c in service_depth_six.stream_with_fallback(messages, ["model-a", "model-b"])
    ]
    assert res_six == ["ok"]
    assert breaker_depth_six.failures == ["model-a"]


@pytest.mark.parametrize("invalid_code", [99, 600, "400", False, True])
async def test_ac4_invalid_or_out_of_range_status_codes_are_ignored_and_trip_breaker(
    invalid_code: object,
) -> None:
    llm = FakeLlmProvider(
        {"model-a": _HttpStatusError("weird error", status_code=invalid_code), "model-b": ["ok"]}
    )
    breaker = FakeCircuitBreaker()
    service = FallbackService(llm, breaker)

    chunks = [
        c.token
        async for c in service.stream_with_fallback(
            [LlmMessage(role="user", content="hi")], ["model-a", "model-b"]
        )
    ]

    assert chunks == ["ok"]
    assert breaker.failures == ["model-a"]


async def test_ac4_non_int_code_falls_through_to_cause_http_status() -> None:
    outer = _HttpStatusError("sdk wrapper", code="invalid_request_error")
    outer.__cause__ = _ResponseHttpError("upstream 400", status_code=400)

    llm = FakeLlmProvider({"model-a": outer, "model-b": ["ok"]})
    breaker = FakeCircuitBreaker()
    service = FallbackService(llm, breaker)

    chunks = [
        c.token
        async for c in service.stream_with_fallback(
            [LlmMessage(role="user", content="hi")], ["model-a", "model-b"]
        )
    ]

    assert chunks == ["ok"]
    assert breaker.failures == []


async def test_ac4_value_error_with_transient_status_code_still_trips_breaker() -> None:
    llm = FakeLlmProvider(
        {"model-a": _ValueErrorWithStatus("upstream 503", status_code=503), "model-b": ["ok"]}
    )
    breaker = FakeCircuitBreaker()
    service = FallbackService(llm, breaker)

    chunks = [
        c.token
        async for c in service.stream_with_fallback(
            [LlmMessage(role="user", content="hi")], ["model-a", "model-b"]
        )
    ]

    assert chunks == ["ok"]
    assert breaker.failures == ["model-a"]


async def test_ac4_repeated_4xx_never_opens_shared_circuit_breaker_while_5xx_opens_it() -> None:
    redis_client, _store = _build_in_memory_redis()
    adapter = CircuitBreakerAdapter(redis_client)
    messages = [LlmMessage(role="user", content="hi")]

    # 비일시적 4xx 오류가 FAILURE_THRESHOLD(5) 이상 반복되어도 서킷은 closed 유지
    non_breaker_errors: list[Exception] = [
        _HttpStatusError("400", status_code=400),
        _HttpStatusError("401", status_code=401),
        _HttpStatusError("403", status_code=403),
        _HttpStatusError("422", status_code=422),
        ValueError("invalid input"),
        TypeError("wrong type"),
    ]
    for err in non_breaker_errors:
        service = FallbackService(FakeLlmProvider({"model-a": err, "model-b": ["ok"]}), adapter)
        tokens = [
            c.token async for c in service.stream_with_fallback(messages, ["model-a", "model-b"])
        ]
        assert tokens == ["ok"]

    snap_after_4xx = await adapter.get_state("model-a")
    assert snap_after_4xx.status == "closed"
    assert snap_after_4xx.failure_count == 0

    # 이후 정상 요청은 model-a에서 정상 처리됨
    healthy_llm = FakeLlmProvider({"model-a": ["정상응답"], "model-b": ["미호출"]})
    healthy_service = FallbackService(healthy_llm, adapter)
    healthy_tokens = [
        c.token
        async for c in healthy_service.stream_with_fallback(messages, ["model-a", "model-b"])
    ]
    assert healthy_tokens == ["정상응답"]
    assert healthy_llm.called_models == ["model-a"]

    # 반면 일시적 503 오류가 FAILURE_THRESHOLD(5)회 누적되면 서킷이 open되어 다음 호출에서 스킵됨
    for _ in range(FAILURE_THRESHOLD):
        service = FallbackService(
            FakeLlmProvider(
                {"model-a": _HttpStatusError("503", status_code=503), "model-b": ["b"]}
            ),
            adapter,
        )
        tokens = [
            c.token async for c in service.stream_with_fallback(messages, ["model-a", "model-b"])
        ]
        assert tokens == ["b"]

    snap_after_5xx = await adapter.get_state("model-a")
    assert snap_after_5xx.status == "open"
    assert snap_after_5xx.failure_count == FAILURE_THRESHOLD

    probe_llm = FakeLlmProvider({"model-a": ["차단되어야함"], "model-b": ["스킵후폴백"]})
    probe_service = FallbackService(probe_llm, adapter)
    probe_tokens = [
        c.token async for c in probe_service.stream_with_fallback(messages, ["model-a", "model-b"])
    ]
    assert probe_tokens == ["스킵후폴백"]
    assert probe_llm.called_models == ["model-b"]


# --- AC5: 부분 스트림 도중 비일시적 오류 발생 시 폴백 중단 + 서킷 미누적 ---


@pytest.mark.parametrize(
    "cause",
    [
        _HttpStatusError("bad request", status_code=400),
        _HttpStatusError("unauthorized", status_code=401),
        _HttpStatusError("forbidden", status_code=403),
        _HttpStatusError("unprocessable", status_code=422),
        _wrap_cause_chain(_HttpStatusError("wrapped 400", status_code=400), depth=2),
        ValueError("invalid output schema"),
        TypeError("unexpected type"),
    ],
)
async def test_ac5_partial_stream_non_breaker_error_stops_without_fallback_or_breaker_trip(
    cause: Exception,
) -> None:
    llm = FakeLlmProvider({"model-a": ["부분", cause], "model-b": ["오염방지"]})
    breaker = FakeCircuitBreaker()
    service = FallbackService(llm, breaker)

    emitted: list[StreamChunk] = []
    with pytest.raises(PartialStreamFailedError) as exc_info:
        async for chunk in service.stream_with_fallback(
            [LlmMessage(role="user", content="hi")], ["model-a", "model-b"]
        ):
            emitted.append(chunk)

    assert [(c.model, c.token) for c in emitted] == [("model-a", "부분")]
    assert llm.called_models == ["model-a"]
    assert breaker.failures == []
    assert breaker.successes == []
    assert exc_info.value.model == "model-a"
    assert exc_info.value.attempted == ["model-a"]
    assert exc_info.value.cause is cause


# --- AC6: 프로바이더 기본 모델 라우팅·팩토리·공백 방어·/breakers E2E ---


def test_ac6_resolve_chain_edge_cases_for_blank_and_custom_preferred_models() -> None:
    settings = Settings(llm_provider="openai", openai_model=None, llm_fallback_chain=None)
    routing = LlmRoutingService(settings)

    base_chain = routing.resolve_chain()
    assert base_chain[0] == DEFAULT_OPENAI_MODEL
    assert all(m.strip() != "" for m in base_chain)

    # 빈 문자열·공백·개행 preferred_model 모두 기본 체인과 동일
    for blank in ("", "   ", "\t\n "):
        assert routing.resolve_chain(preferred_model=blank) == base_chain

    # 체인에 없는 신규 모델은 공백 제거 후 선두 추가
    assert routing.resolve_chain(preferred_model="  gpt-4o  ") == ["gpt-4o", *base_chain]

    # 이미 체인에 있는 주 모델은 중복 없이 유지
    assert routing.resolve_chain(preferred_model=f"  {DEFAULT_OPENAI_MODEL}  ") == base_chain

    # 반환 리스트 변경이 내부 상태에 영향 없음
    base_chain.append("mutated")
    assert "mutated" not in routing.resolve_chain()


async def test_ac6_gateway_stream_routes_to_provider_default_with_blank_preferred_model() -> None:
    for provider, extra, expected_model in [
        ("openai", {"openai_model": "   "}, DEFAULT_OPENAI_MODEL),
        ("gemini", {"google_model": None}, DEFAULT_GEMINI_MODEL),
    ]:
        llm = FakeLlmProvider({expected_model: ["정답"]})
        breaker = FakeCircuitBreaker()
        fallback = FallbackService(llm, breaker)
        cost_repo = FakeLlmCostLogRepository()
        cost_tracking = CostTrackingService(cost_repo, {})
        routing = LlmRoutingService(
            Settings(
                llm_provider=provider,
                llm_fallback_chain=None,
                **extra,  # type: ignore[arg-type]
            )
        )
        gateway = LlmGatewayService(fallback, cost_tracking, routing)

        tokens = [
            token
            async for token in gateway.stream(
                GatewayCallCommand(
                    messages=[LlmMessage(role="user", content="질문")],
                    feature="qa",
                    tenant="default",
                    preferred_model="   ",
                )
            )
        ]

        assert tokens == ["정답"]
        assert llm.called_models == [expected_model]
        assert cost_repo.logs[0].model == expected_model


def test_ac6_provider_factories_handle_blank_and_padded_option_models(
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

    factories = [
        (
            "openai",
            provider_factory._openai_factory(Settings(llm_provider="openai", openai_model="   ")),
            DEFAULT_OPENAI_MODEL,
        ),
        (
            "gemini",
            provider_factory._gemini_factory(Settings(llm_provider="gemini", google_model="   ")),
            DEFAULT_GEMINI_MODEL,
        ),
        (
            "groq",
            provider_factory._groq_factory(Settings(llm_provider="groq", groq_model="   ")),
            DEFAULT_GROQ_MODEL,
        ),
        (
            "claude",
            provider_factory._claude_factory(Settings(llm_provider="claude", claude_model="   ")),
            DEFAULT_CLAUDE_MODEL,
        ),
    ]

    for provider, factory_fn, expected_default in factories:
        captured.clear()
        factory_fn(LlmOptions(model="   "))
        factory_fn(LlmOptions(model="  custom-model  "))
        assert captured == [(provider, expected_default), (provider, "custom-model")]


@pytest.mark.parametrize(
    ("settings_kwargs", "expected_first", "expected_exact"),
    [
        ({"llm_provider": "openai", "openai_model": None}, DEFAULT_OPENAI_MODEL, None),
        ({"llm_provider": "openai", "openai_model": "   "}, DEFAULT_OPENAI_MODEL, None),
        ({"llm_provider": "gemini", "google_model": None}, DEFAULT_GEMINI_MODEL, None),
        ({"llm_provider": "gemini", "google_model": "   "}, DEFAULT_GEMINI_MODEL, None),
        ({"llm_provider": "groq", "groq_model": "   "}, DEFAULT_GROQ_MODEL, None),
        (
            {"llm_provider": "claude", "claude_model": "   "},
            DEFAULT_CLAUDE_MODEL,
            [DEFAULT_CLAUDE_MODEL],
        ),
        (
            {"llm_provider": "ollama", "ollama_model": "   "},
            DEFAULT_CHAIN[0],
            list(DEFAULT_CHAIN),
        ),
    ],
)
async def test_ac6_get_breakers_e2e_never_exposes_blank_model_and_matches_provider_default(
    settings_kwargs: dict[str, str | None],
    expected_first: str,
    expected_exact: list[str] | None,
) -> None:
    breaker = FakeCircuitBreaker()
    app.dependency_overrides[get_circuit_breaker] = lambda: breaker
    app.dependency_overrides[get_settings] = lambda: Settings(
        llm_fallback_chain=None,
        **settings_kwargs,  # type: ignore[arg-type]
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/llm-gateway/breakers")

    assert response.status_code == 200
    models = [item["model"] for item in response.json()]
    assert models[0] == expected_first
    assert all(m.strip() != "" for m in models)
    if expected_exact is not None:
        assert models == expected_exact
