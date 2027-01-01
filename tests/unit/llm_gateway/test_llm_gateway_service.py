import asyncio
import json
import logging
import math
from collections.abc import AsyncIterator, Sequence
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from redis.asyncio import Redis

from ai_service.core.config import Settings
from ai_service.llm_gateway.application.cost_tracking_service import (
    CostTrackingService,
    ModelCostEntry,
)
from ai_service.llm_gateway.application.fallback_service import (
    AllFallbacksFailedError,
    FallbackService,
    PartialStreamFailedError,
    StreamChunk,
)
from ai_service.llm_gateway.application.langsmith_tracing_service import (
    LangSmithTracingService,
    LlmRunParams,
)
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.application.llm_routing_service import LlmRoutingService
from ai_service.llm_gateway.infrastructure.providers.langchain_provider import (
    LangChainLlmProvider,
)
from ai_service.llm_gateway.schemas import GatewayCallCommand, LlmMessage, LlmOptions
from ai_service.rag.application.agentic_ask_use_case import AgenticAskUseCase
from ai_service.rag.application.ask_use_case import AskUseCase
from ai_service.rag.application.filter.rag_content_validator import RagContentValidator
from ai_service.rag.application.filter.secret_pii_scanner import SecretPiiScanner
from ai_service.rag.application.get_session_use_case import GetSessionUseCase
from ai_service.rag.application.get_sessions_use_case import GetSessionsUseCase
from ai_service.rag.application.query_complexity_router import QueryComplexityRouter
from ai_service.rag.infrastructure.messaging.ask_requested_consumer import (
    AskRequestedConsumer,
)
from ai_service.rag.rag_composition import RagComposition
from ai_service.rag.repository import ConversationSessionRepository
from ai_service.rag.schemas import GuardrailVerdict, IterationBudget
from tests.unit.llm_gateway.fakes import (
    FakeCircuitBreaker,
    FakeLlmCostLogRepository,
    FakeLlmProvider,
)


async def _collect_stream(service: LlmGatewayService, command: GatewayCallCommand) -> str:
    tokens = [token async for token in service.stream(command)]
    return "".join(tokens)


async def test_stream_yields_tokens_and_tracks_cost() -> None:
    llm = FakeLlmProvider({"primary": ["he", "llo"]})
    breaker = FakeCircuitBreaker()
    fallback = FallbackService(llm, breaker)
    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(
        cost_repo, {"primary": ModelCostEntry(prompt=1.0, completion=1.0)}
    )
    routing = LlmRoutingService(Settings(llm_provider="ollama", ollama_model="primary"))
    service = LlmGatewayService(fallback, cost_tracking, routing)

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="hi")], feature="qa", tenant="default"
    )
    answer = await _collect_stream(service, command)

    assert answer == "hello"
    assert len(cost_repo.logs) == 1
    assert cost_repo.logs[0].model == "primary"
    assert cost_repo.logs[0].fallback_used is False
    assert cost_repo.logs[0].attempted_models == ["primary"]
    assert cost_repo.logs[0].completion_tokens == math.ceil(len("hello") / 4)


async def test_stream_marks_fallback_used_when_secondary_model_wins() -> None:
    llm = FakeLlmProvider({"model-a": RuntimeError("boom"), "model-b": ["응답", "완료입니다"]})
    breaker = FakeCircuitBreaker()
    fallback = FallbackService(llm, breaker)
    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(cost_repo, {})
    routing = LlmRoutingService(
        Settings(llm_provider="ollama", ollama_model="model-a", llm_fallback_chain="model-b")
    )
    service = LlmGatewayService(fallback, cost_tracking, routing)

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="hi")], feature="qa", tenant="default"
    )
    answer = await _collect_stream(service, command)

    assert answer == "응답완료입니다"
    assert cost_repo.logs[0].fallback_used is True
    assert cost_repo.logs[0].model == "model-b"
    assert cost_repo.logs[0].attempted_models == ["model-a", "model-b"]
    assert cost_repo.logs[0].completion_tokens == math.ceil(len("응답완료입니다") / 4)


async def test_stream_empty_output_records_zero_completion_tokens() -> None:
    llm = FakeLlmProvider({"primary": []})
    breaker = FakeCircuitBreaker()
    fallback = FallbackService(llm, breaker)
    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(cost_repo, {})
    routing = LlmRoutingService(Settings(llm_provider="ollama", ollama_model="primary"))
    service = LlmGatewayService(fallback, cost_tracking, routing)

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="hi")], feature="qa", tenant="default"
    )
    answer = await _collect_stream(service, command)

    assert answer == ""
    assert len(cost_repo.logs) == 1
    assert cost_repo.logs[0].completion_tokens == 0


async def test_stream_falls_back_to_chunk_model_when_chunk_attempted_is_empty() -> None:
    class LegacyFallback:
        async def stream_with_fallback(
            self,
            messages: list[LlmMessage],
            chain: Sequence[str],
            options: LlmOptions | None = None,
        ) -> AsyncIterator[StreamChunk]:
            yield StreamChunk(model="legacy-model", token="12345678")

    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(cost_repo, {})
    routing = LlmRoutingService(Settings(llm_provider="ollama", ollama_model="legacy-model"))
    service = LlmGatewayService(LegacyFallback(), cost_tracking, routing)  # type: ignore[arg-type]

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="hi")], feature="qa", tenant="default"
    )
    answer = await _collect_stream(service, command)

    assert answer == "12345678"
    assert cost_repo.logs[0].attempted_models == ["legacy-model"]
    assert cost_repo.logs[0].completion_tokens == 2


async def test_stream_passes_char_based_completion_tokens_to_langsmith() -> None:
    recorded_runs: list[LlmRunParams] = []

    class FakeTracing:
        async def log_llm_run(self, params: LlmRunParams) -> None:
            recorded_runs.append(params)

    llm = FakeLlmProvider({"primary": ["abcdefghij"]})
    breaker = FakeCircuitBreaker()
    fallback = FallbackService(llm, breaker)
    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(cost_repo, {})
    routing = LlmRoutingService(Settings(llm_provider="ollama", ollama_model="primary"))
    service = LlmGatewayService(
        fallback,
        cost_tracking,
        routing,
        langsmith_tracing=FakeTracing(),  # type: ignore[arg-type]
    )

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="hi")], feature="qa", tenant="default"
    )
    answer = await _collect_stream(service, command)
    await asyncio.sleep(0)

    assert answer == "abcdefghij"
    assert len(recorded_runs) == 1
    assert recorded_runs[0].completion_tokens == math.ceil(len("abcdefghij") / 4)
    assert recorded_runs[0].answer == "abcdefghij"


async def test_stream_propagates_partial_stream_error_without_fallback_or_cost_log() -> None:
    cause = RuntimeError("mid-stream disconnect")
    llm = FakeLlmProvider({"model-a": ["안녕", cause], "model-b": ["오염응답"]})
    breaker = FakeCircuitBreaker()
    fallback = FallbackService(llm, breaker)
    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(cost_repo, {})
    routing = LlmRoutingService(
        Settings(llm_provider="ollama", ollama_model="model-a", llm_fallback_chain="model-b")
    )
    service = LlmGatewayService(fallback, cost_tracking, routing)

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="hi")], feature="qa", tenant="default"
    )
    received: list[str] = []

    with pytest.raises(PartialStreamFailedError) as exc_info:
        async for token in service.stream(command):
            received.append(token)

    assert received == ["안녕"]
    assert llm.called_models == ["model-a"]
    assert breaker.failures == ["model-a"]
    assert cost_repo.logs == []
    assert isinstance(exc_info.value, AllFallbacksFailedError)
    assert exc_info.value.model == "model-a"
    assert exc_info.value.attempted == ["model-a"]
    assert exc_info.value.cause is cause


async def test_stream_preserves_order_and_deduplicates_across_three_model_chain() -> None:
    llm = FakeLlmProvider(
        {
            "model-a": RuntimeError("first failed"),
            "model-b": RuntimeError("second failed"),
            "model-c": ["a", "b", "c", "d", "e"],
        }
    )
    breaker = FakeCircuitBreaker()
    fallback = FallbackService(llm, breaker)
    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(cost_repo, {})
    routing = LlmRoutingService(
        Settings(
            llm_provider="ollama",
            ollama_model="model-a",
            llm_fallback_chain="model-b,model-c",
        )
    )
    service = LlmGatewayService(fallback, cost_tracking, routing)

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="hi")], feature="qa", tenant="default"
    )
    answer = await _collect_stream(service, command)

    assert answer == "abcde"
    assert len(cost_repo.logs) == 1
    log = cost_repo.logs[0]
    assert log.model == "model-c"
    assert log.fallback_used is True
    assert log.attempted_models == ["model-a", "model-b", "model-c"]
    # 청크 횟수(5)가 아닌 글자 수 기준 ceil(5 / 4) == 2
    assert log.completion_tokens == 2


@pytest.mark.parametrize(
    ("chunks", "expected_tokens"),
    [
        ([], 0),
        (["a"], 1),
        (["abcd"], 1),
        (["abcde"], 2),
        (["a", "b", "c", "d"], 1),
    ],
)
async def test_stream_completion_tokens_boundary_lengths(
    chunks: list[str], expected_tokens: int
) -> None:
    recorded_runs: list[LlmRunParams] = []

    class FakeTracing:
        async def log_llm_run(self, params: LlmRunParams) -> None:
            recorded_runs.append(params)

    llm = FakeLlmProvider({"primary": list(chunks)})
    breaker = FakeCircuitBreaker()
    fallback = FallbackService(llm, breaker)
    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(cost_repo, {})
    routing = LlmRoutingService(Settings(llm_provider="ollama", ollama_model="primary"))
    service = LlmGatewayService(
        fallback,
        cost_tracking,
        routing,
        langsmith_tracing=FakeTracing(),  # type: ignore[arg-type]
    )

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="1234")], feature="qa", tenant="default"
    )
    await _collect_stream(service, command)
    await asyncio.sleep(0)

    assert cost_repo.logs[0].completion_tokens == expected_tokens
    assert recorded_runs[0].completion_tokens == expected_tokens


async def test_ask_consumer_publishes_error_and_skips_done_on_partial_stream_failure() -> None:
    llm = FakeLlmProvider(
        {"model-a": ["안녕", RuntimeError("upstream reset")], "model-b": ["오염"]}
    )
    breaker = FakeCircuitBreaker()
    fallback = FallbackService(llm, breaker)
    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(cost_repo, {})
    routing = LlmRoutingService(
        Settings(llm_provider="ollama", ollama_model="model-a", llm_fallback_chain="model-b")
    )
    gateway = LlmGatewayService(fallback, cost_tracking, routing)

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_ask_execute(_command: object) -> AsyncIterator[str]:
        async for token in gateway.stream(
            GatewayCallCommand(
                messages=[LlmMessage(role="user", content="질문")],
                feature="qa",
                tenant="default",
            )
        ):
            yield token

    ask_use_case_mock.execute.side_effect = fake_ask_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=None)
    session_repo_mock.persist = AsyncMock(return_value=None)
    session_repo_mock.update = AsyncMock(return_value=None)

    composition = RagComposition(
        ask_use_case=ask_use_case_mock,
        agentic_ask_use_case=MagicMock(spec=AgenticAskUseCase),
        query_complexity_router=router_mock,
        rag_validator=validator_mock,
        secret_pii_scanner=SecretPiiScanner(),
        get_session_use_case=MagicMock(spec=GetSessionUseCase),
        get_sessions_use_case=MagicMock(spec=GetSessionsUseCase),
        delete_session_use_case=MagicMock(),
        session_repo=session_repo_mock,
        budget=IterationBudget.of(3, 1000, 5000),
        confidence_threshold=0.8,
        hyde_max_query_words=5,
        guardrail_enabled=False,
    )
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    payload = json.dumps(
        {"jobId": "job-partial-1", "userId": "user-1", "question": "질문"}
    ).encode("utf-8")
    await consumer._handle_record(payload)

    events = [call.args[1] for call in redis_mock.xadd.await_args_list]
    token_events = [e for e in events if e.get("type") == "token"]
    error_events = [e for e in events if e.get("type") == "error"]
    done_events = [e for e in events if e.get("type") == "done"]

    assert [e["data"] for e in token_events] == ["안녕"]
    assert len(error_events) == 1
    assert "model-a" in error_events[0]["data"]
    assert done_events == []
    assert llm.called_models == ["model-a"]


async def test_stream_retains_and_cleans_up_langsmith_background_tasks() -> None:
    release = asyncio.Event()
    recorded_runs: list[LlmRunParams] = []

    class SlowFakeTracing:
        async def log_llm_run(self, params: LlmRunParams) -> None:
            await release.wait()
            recorded_runs.append(params)

    llm = FakeLlmProvider({"primary": ["ok"]})
    breaker = FakeCircuitBreaker()
    fallback = FallbackService(llm, breaker)
    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(cost_repo, {})
    routing = LlmRoutingService(Settings(llm_provider="ollama", ollama_model="primary"))
    service = LlmGatewayService(
        fallback,
        cost_tracking,
        routing,
        langsmith_tracing=SlowFakeTracing(),  # type: ignore[arg-type]
    )

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="hi")], feature="qa", tenant="tenant-a"
    )
    answer = await _collect_stream(service, command)

    assert answer == "ok"
    assert len(service._background_tasks) == 1

    release.set()
    await service.wait_background_tasks()

    assert service._background_tasks == set()
    assert len(recorded_runs) == 1
    assert recorded_runs[0].feature == "qa"
    assert recorded_runs[0].tenant == "tenant-a"


async def test_wait_background_tasks_isolates_langsmith_error_and_cleans_up(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FailingClient:
        def create_run(self, **kwargs: object) -> None:
            raise ConnectionError("langsmith unreachable")

        def update_run(self, run_id: str, **kwargs: object) -> None:
            return None

    tracing = LangSmithTracingService(
        Settings(langsmith_tracing=True, langsmith_api_key="ls-key"),
        client_factory=lambda _: FailingClient(),
    )
    llm = FakeLlmProvider({"primary": ["응답"]})
    fallback = FallbackService(llm, FakeCircuitBreaker())
    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(cost_repo, {})
    routing = LlmRoutingService(Settings(llm_provider="ollama", ollama_model="primary"))
    service = LlmGatewayService(fallback, cost_tracking, routing, langsmith_tracing=tracing)

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="hi")], feature="qa", tenant="default"
    )
    with caplog.at_level(logging.WARNING):
        answer = await _collect_stream(service, command)
        await service.wait_background_tasks()

    assert answer == "응답"
    assert service._background_tasks == set()
    assert any("LangSmith 기록 실패" in record.getMessage() for record in caplog.records)


async def test_wait_background_tasks_noop_when_no_tasks() -> None:
    llm = FakeLlmProvider({"primary": ["ok"]})
    fallback = FallbackService(llm, FakeCircuitBreaker())
    cost_tracking = CostTrackingService(FakeLlmCostLogRepository(), {})
    routing = LlmRoutingService(Settings(llm_provider="ollama", ollama_model="primary"))
    service = LlmGatewayService(fallback, cost_tracking, routing)

    await service.wait_background_tasks()

    assert service._background_tasks == set()


@pytest.mark.parametrize(
    ("tracing_enabled", "api_key"),
    [(False, "ls-key"), (True, None)],
)
async def test_stream_with_disabled_langsmith_skips_client_and_cleans_up_tasks(
    tracing_enabled: bool,
    api_key: str | None,
) -> None:
    factory_called = False

    def failing_if_called(_: str) -> object:
        nonlocal factory_called
        factory_called = True
        raise AssertionError("비활성 상태에서 SDK 클라이언트가 호출되면 안 됩니다")

    tracing = LangSmithTracingService(
        Settings(langsmith_tracing=tracing_enabled, langsmith_api_key=api_key),
        client_factory=failing_if_called,  # type: ignore[arg-type]
    )
    llm = FakeLlmProvider({"primary": ["정상"]})
    fallback = FallbackService(llm, FakeCircuitBreaker())
    cost_tracking = CostTrackingService(FakeLlmCostLogRepository(), {})
    routing = LlmRoutingService(Settings(llm_provider="ollama", ollama_model="primary"))
    service = LlmGatewayService(fallback, cost_tracking, routing, langsmith_tracing=tracing)

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="hi")], feature="qa", tenant="default"
    )
    answer = await _collect_stream(service, command)
    await asyncio.sleep(0)
    await service.wait_background_tasks()

    assert answer == "정상"
    assert factory_called is False
    assert service._background_tasks == set()


async def test_stream_aclose_propagates_through_fallback_and_provider_to_raw_astream() -> None:
    raw_yielded: list[str] = []
    raw_aclose_calls = 0

    class _TrackedRawStream:
        def __init__(self) -> None:
            self._chunks = ["첫번째", "두번째", "세번째"]
            self._index = 0

        def __aiter__(self) -> "_TrackedRawStream":
            return self

        async def __anext__(self) -> SimpleNamespace:
            if self._index >= len(self._chunks):
                raise StopAsyncIteration
            token = self._chunks[self._index]
            self._index += 1
            raw_yielded.append(token)
            return SimpleNamespace(content=token)

        async def aclose(self) -> None:
            nonlocal raw_aclose_calls
            raw_aclose_calls += 1

    class _FakeChatModel:
        def astream(self, _messages: object) -> _TrackedRawStream:
            return _TrackedRawStream()

    provider = LangChainLlmProvider(lambda _opts: _FakeChatModel())  # type: ignore[arg-type,return-value]
    breaker = FakeCircuitBreaker()
    fallback = FallbackService(provider, breaker)
    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(cost_repo, {})
    routing = LlmRoutingService(Settings(llm_provider="ollama", ollama_model="primary"))
    service = LlmGatewayService(fallback, cost_tracking, routing)

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="hi")], feature="qa", tenant="default"
    )
    stream = service.stream(command)
    first = await anext(stream)
    await stream.aclose()  # type: ignore[attr-defined]

    assert first == "첫번째"
    assert raw_yielded == ["첫번째"]
    assert raw_aclose_calls == 1
    assert breaker.failures == []
    assert breaker.successes == []
    assert cost_repo.logs == []


async def test_stream_handles_fallback_without_aclose_and_isolates_aclose_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _NoAcloseIterator:
        def __init__(self) -> None:
            self._items = [StreamChunk(model="primary", token="ok", attempted=("primary",))]
            self._idx = 0

        def __aiter__(self) -> "_NoAcloseIterator":
            return self

        async def __anext__(self) -> StreamChunk:
            if self._idx >= len(self._items):
                raise StopAsyncIteration
            item = self._items[self._idx]
            self._idx += 1
            return item

    class _NoAcloseFallback:
        def stream_with_fallback(
            self,
            messages: list[LlmMessage],
            chain: Sequence[str],
            options: LlmOptions | None = None,
        ) -> _NoAcloseIterator:
            return _NoAcloseIterator()

    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(cost_repo, {})
    routing = LlmRoutingService(Settings(llm_provider="ollama", ollama_model="primary"))
    service = LlmGatewayService(_NoAcloseFallback(), cost_tracking, routing)  # type: ignore[arg-type]

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="hi")], feature="qa", tenant="default"
    )
    assert await _collect_stream(service, command) == "ok"
    assert len(cost_repo.logs) == 1

    class _FailingAcloseIterator(_NoAcloseIterator):
        async def aclose(self) -> None:
            raise RuntimeError("socket already closed")

    class _FailingAcloseFallback:
        def stream_with_fallback(
            self,
            messages: list[LlmMessage],
            chain: Sequence[str],
            options: LlmOptions | None = None,
        ) -> _FailingAcloseIterator:
            return _FailingAcloseIterator()

    cost_repo_err = FakeLlmCostLogRepository()
    service_err = LlmGatewayService(
        _FailingAcloseFallback(),  # type: ignore[arg-type]
        CostTrackingService(cost_repo_err, {}),
        routing,
    )
    with caplog.at_level(logging.WARNING):
        assert await _collect_stream(service_err, command) == "ok"
    assert len(cost_repo_err.logs) == 1
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    cause = RuntimeError("mid-stream broken")

    class _PartialErrorWithFailingAcloseIterator:
        def __init__(self) -> None:
            self._step = 0

        def __aiter__(self) -> "_PartialErrorWithFailingAcloseIterator":
            return self

        async def __anext__(self) -> StreamChunk:
            if self._step == 0:
                self._step = 1
                return StreamChunk(model="primary", token="부분", attempted=("primary",))
            raise PartialStreamFailedError("primary", ["primary"], cause=cause)

        async def aclose(self) -> None:
            raise RuntimeError("socket already closed")

    class _PartialErrorFallback:
        def stream_with_fallback(
            self,
            messages: list[LlmMessage],
            chain: Sequence[str],
            options: LlmOptions | None = None,
        ) -> _PartialErrorWithFailingAcloseIterator:
            return _PartialErrorWithFailingAcloseIterator()

    service_partial = LlmGatewayService(
        _PartialErrorFallback(),  # type: ignore[arg-type]
        CostTrackingService(FakeLlmCostLogRepository(), {}),
        routing,
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(PartialStreamFailedError) as exc_info:
        await _collect_stream(service_partial, command)
    assert exc_info.value.cause is cause
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)
