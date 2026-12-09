import asyncio
import math
from collections.abc import AsyncIterator, Sequence

from ai_service.core.config import Settings
from ai_service.llm_gateway.application.cost_tracking_service import (
    CostTrackingService,
    ModelCostEntry,
)
from ai_service.llm_gateway.application.fallback_service import FallbackService, StreamChunk
from ai_service.llm_gateway.application.langsmith_tracing_service import LlmRunParams
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.application.llm_routing_service import LlmRoutingService
from ai_service.llm_gateway.schemas import GatewayCallCommand, LlmMessage, LlmOptions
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
