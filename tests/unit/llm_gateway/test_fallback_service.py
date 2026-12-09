import pytest

from ai_service.llm_gateway.application.fallback_service import (
    AllFallbacksFailedError,
    FallbackService,
    PartialStreamFailedError,
    StreamChunk,
)
from ai_service.llm_gateway.schemas import LlmMessage
from tests.unit.llm_gateway.fakes import FakeCircuitBreaker, FakeLlmProvider


async def _collect(service: FallbackService, chain: list[str]) -> list[tuple[str, str | None]]:
    messages = [LlmMessage(role="user", content="hi")]
    return [
        (chunk.model, chunk.token) async for chunk in service.stream_with_fallback(messages, chain)
    ]


async def test_first_model_success_short_circuits() -> None:
    llm = FakeLlmProvider({"a": ["h", "i"]})
    breaker = FakeCircuitBreaker()
    service = FallbackService(llm, breaker)

    result = await _collect(service, ["a", "b"])

    assert result == [("a", "h"), ("a", "i")]
    assert breaker.successes == ["a"]
    assert breaker.failures == []


async def test_skips_model_blocked_by_open_breaker() -> None:
    llm = FakeLlmProvider({"b": ["ok"]})
    breaker = FakeCircuitBreaker(blocked={"a"})
    service = FallbackService(llm, breaker)

    result = await _collect(service, ["a", "b"])

    assert result == [("b", "ok")]


async def test_falls_back_to_next_model_on_failure() -> None:
    llm = FakeLlmProvider({"a": RuntimeError("boom"), "b": ["ok"]})
    breaker = FakeCircuitBreaker()
    service = FallbackService(llm, breaker)

    result = await _collect(service, ["a", "b"])

    assert result == [("b", "ok")]
    assert breaker.failures == ["a"]
    assert breaker.successes == ["b"]


async def test_all_models_failing_raises_with_attempted_list() -> None:
    llm = FakeLlmProvider({"a": RuntimeError("x"), "b": RuntimeError("y")})
    breaker = FakeCircuitBreaker()
    service = FallbackService(llm, breaker)

    with pytest.raises(AllFallbacksFailedError) as exc_info:
        await _collect(service, ["a", "b"])

    assert exc_info.value.attempted == ["a", "b"]


async def test_partial_stream_failure_stops_without_fallback() -> None:
    cause = RuntimeError("connection dropped")
    llm = FakeLlmProvider({"model-a": ["안녕", cause], "model-b": ["대체응답"]})
    breaker = FakeCircuitBreaker()
    service = FallbackService(llm, breaker)

    emitted: list[StreamChunk] = []
    messages = [LlmMessage(role="user", content="hi")]

    with pytest.raises(PartialStreamFailedError) as exc_info:
        async for chunk in service.stream_with_fallback(messages, ["model-a", "model-b"]):
            emitted.append(chunk)

    assert [(c.model, c.token) for c in emitted] == [("model-a", "안녕")]
    assert llm.called_models == ["model-a"]
    assert breaker.failures == ["model-a"]
    assert breaker.successes == []

    err = exc_info.value
    assert isinstance(err, AllFallbacksFailedError)
    assert err.model == "model-a"
    assert err.attempted == ["model-a"]
    assert err.cause is cause
    assert err.__cause__ is cause
    assert "model-a" in str(err)


async def test_partial_stream_failure_after_open_breaker_skip_records_only_attempted() -> None:
    cause = RuntimeError("stream reset")
    llm = FakeLlmProvider({"model-b": ["부분", cause], "model-c": ["호출금지"]})
    breaker = FakeCircuitBreaker(blocked={"model-a"})
    service = FallbackService(llm, breaker)

    emitted: list[StreamChunk] = []
    messages = [LlmMessage(role="user", content="hi")]

    with pytest.raises(PartialStreamFailedError) as exc_info:
        async for chunk in service.stream_with_fallback(
            messages, ["model-a", "model-b", "model-c"]
        ):
            emitted.append(chunk)

    assert [(c.model, c.token, c.attempted) for c in emitted] == [
        ("model-b", "부분", ("model-b",))
    ]
    assert llm.called_models == ["model-b"]
    assert breaker.failures == ["model-b"]
    assert breaker.successes == []
    assert exc_info.value.model == "model-b"
    assert exc_info.value.attempted == ["model-b"]
    assert exc_info.value.cause is cause


def test_partial_stream_failed_error_defaults_and_defensive_copy() -> None:
    source = ["model-a"]
    err = PartialStreamFailedError("model-a", source)
    source.append("mutated")

    assert isinstance(err, AllFallbacksFailedError)
    assert err.model == "model-a"
    assert err.attempted == ["model-a"]
    assert err.cause is None
    assert "모델 model-a 스트리밍 도중 실패" in str(err)


async def test_partial_stream_failure_after_prior_fallback_preserves_attempted_order() -> None:
    cause = RuntimeError("mid-stream error")
    llm = FakeLlmProvider(
        {
            "model-a": RuntimeError("initial failure"),
            "model-b": ["첫토큰", cause],
            "model-c": ["호출되면안됨"],
        }
    )
    breaker = FakeCircuitBreaker()
    service = FallbackService(llm, breaker)

    emitted: list[StreamChunk] = []
    messages = [LlmMessage(role="user", content="hi")]

    with pytest.raises(PartialStreamFailedError) as exc_info:
        async for chunk in service.stream_with_fallback(
            messages, ["model-a", "model-b", "model-c"]
        ):
            emitted.append(chunk)

    assert [(c.model, c.token, c.attempted) for c in emitted] == [
        ("model-b", "첫토큰", ("model-a", "model-b"))
    ]
    assert llm.called_models == ["model-a", "model-b"]
    assert breaker.failures == ["model-a", "model-b"]
    assert exc_info.value.model == "model-b"
    assert exc_info.value.attempted == ["model-a", "model-b"]
    assert exc_info.value.cause is cause


async def test_stream_chunk_includes_attempted_models_in_order() -> None:
    llm = FakeLlmProvider({"model-a": RuntimeError("boom"), "model-b": ["응답", "완료"]})
    breaker = FakeCircuitBreaker()
    service = FallbackService(llm, breaker)

    messages = [LlmMessage(role="user", content="hi")]
    chunks = [
        chunk async for chunk in service.stream_with_fallback(messages, ["model-a", "model-b"])
    ]

    assert [(c.model, c.token, c.attempted) for c in chunks] == [
        ("model-b", "응답", ("model-a", "model-b")),
        ("model-b", "완료", ("model-a", "model-b")),
    ]


def test_stream_chunk_attempted_defaults_to_empty_tuple() -> None:
    chunk = StreamChunk(model="model-a", token="hi")
    assert chunk.attempted == ()
