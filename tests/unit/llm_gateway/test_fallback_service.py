import asyncio
import logging
from types import SimpleNamespace

import pytest

from ai_service.llm_gateway.application.fallback_service import (
    AllFallbacksFailedError,
    FallbackService,
    PartialStreamFailedError,
    StreamChunk,
)
from ai_service.llm_gateway.infrastructure.providers.langchain_provider import (
    LangChainLlmProvider,
)
from ai_service.llm_gateway.schemas import LlmMessage, LlmOptions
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


class _FaultyBreaker(FakeCircuitBreaker):
    def __init__(
        self,
        *,
        can_call_error: BaseException | None = None,
        record_success_error: BaseException | None = None,
        record_failure_error: BaseException | None = None,
        blocked: set[str] | None = None,
    ) -> None:
        super().__init__(blocked=blocked)
        self._can_call_error = can_call_error
        self._record_success_error = record_success_error
        self._record_failure_error = record_failure_error

    async def can_call(self, model: str) -> bool:
        if self._can_call_error is not None:
            raise self._can_call_error
        return await super().can_call(model)

    async def record_success(self, model: str) -> None:
        if self._record_success_error is not None:
            raise self._record_success_error
        await super().record_success(model)

    async def record_failure(self, model: str) -> None:
        if self._record_failure_error is not None:
            raise self._record_failure_error
        await super().record_failure(model)


class _StatusCodeError(Exception):
    def __init__(self, message: str, status_code: object) -> None:
        super().__init__(message)
        self.status_code = status_code


class _ResponseStatusError(Exception):
    def __init__(self, message: str, status_code: object) -> None:
        super().__init__(message)
        self.response = SimpleNamespace(status_code=status_code)


class _CodeError(Exception):
    def __init__(self, message: str, code: object) -> None:
        super().__init__(message)
        self.code = code


async def test_record_success_error_preserves_completed_stream_without_recording_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm = FakeLlmProvider({"model-a": ["안녕", "하세요"], "model-b": ["대체"]})
    breaker = _FaultyBreaker(record_success_error=ConnectionError("redis write failed"))
    service = FallbackService(llm, breaker)

    with caplog.at_level(logging.ERROR):
        result = await _collect(service, ["model-a", "model-b"])

    assert result == [("model-a", "안녕"), ("model-a", "하세요")]
    assert llm.called_models == ["model-a"]
    assert breaker.failures == []
    assert any("record_success" in rec.message for rec in caplog.records)


async def test_record_failure_error_continues_to_next_fallback_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm = FakeLlmProvider({"model-a": RuntimeError("upstream error"), "model-b": ["정상"]})
    breaker = _FaultyBreaker(record_failure_error=ConnectionError("redis write failed"))
    service = FallbackService(llm, breaker)

    with caplog.at_level(logging.ERROR):
        result = await _collect(service, ["model-a", "model-b"])

    assert result == [("model-b", "정상")]
    assert llm.called_models == ["model-a", "model-b"]
    assert breaker.successes == ["model-b"]
    assert any("record_failure" in rec.message for rec in caplog.records)


async def test_record_failure_error_during_partial_stream_preserves_original_cause() -> None:
    cause = RuntimeError("mid-stream disconnect")
    llm = FakeLlmProvider({"model-a": ["부분", cause], "model-b": ["호출금지"]})
    breaker = _FaultyBreaker(record_failure_error=ConnectionError("redis write failed"))
    service = FallbackService(llm, breaker)

    emitted: list[StreamChunk] = []
    messages = [LlmMessage(role="user", content="hi")]

    with pytest.raises(PartialStreamFailedError) as exc_info:
        async for chunk in service.stream_with_fallback(messages, ["model-a", "model-b"]):
            emitted.append(chunk)

    assert [(c.model, c.token) for c in emitted] == [("model-a", "부분")]
    assert llm.called_models == ["model-a"]
    assert exc_info.value.cause is cause
    assert exc_info.value.__cause__ is cause


async def test_can_call_error_fails_open_and_proceeds_with_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm = FakeLlmProvider({"model-a": ["응답"]})
    breaker = _FaultyBreaker(can_call_error=ConnectionError("redis read failed"))
    service = FallbackService(llm, breaker)

    with caplog.at_level(logging.ERROR):
        result = await _collect(service, ["model-a"])

    assert result == [("model-a", "응답")]
    assert llm.called_models == ["model-a"]
    assert breaker.successes == ["model-a"]
    assert any("can_call" in rec.message for rec in caplog.records)


def _make_wrapped_cause(inner: Exception) -> Exception:
    outer = RuntimeError("wrapped error")
    outer.__cause__ = inner
    return outer


def _make_wrapped_context(inner: Exception) -> Exception:
    outer = RuntimeError("context error")
    outer.__context__ = inner
    return outer


@pytest.mark.parametrize(
    "error",
    [
        _StatusCodeError("bad request", 400),
        _StatusCodeError("unauthorized", 401),
        _StatusCodeError("forbidden", 403),
        _StatusCodeError("unprocessable", 422),
        _ResponseStatusError("bad request via response", 400),
        _ResponseStatusError("forbidden via response", 403),
        _CodeError("bad request via code", 400),
        _CodeError("unprocessable via code", 422),
        _make_wrapped_cause(_StatusCodeError("inner 400", 400)),
        _make_wrapped_context(_ResponseStatusError("inner 422", 422)),
        ValueError("invalid prompt"),
        TypeError("invalid argument type"),
    ],
)
async def test_non_breaker_errors_do_not_trip_breaker_and_fallback(
    error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    llm = FakeLlmProvider({"model-a": error, "model-b": ["정상"]})
    breaker = FakeCircuitBreaker()
    service = FallbackService(llm, breaker)

    with caplog.at_level(logging.WARNING):
        result = await _collect(service, ["model-a", "model-b"])

    assert result == [("model-b", "정상")]
    assert breaker.failures == []
    assert breaker.successes == ["model-b"]
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)


async def test_non_breaker_error_on_all_models_raises_all_fallbacks_failed() -> None:
    llm = FakeLlmProvider(
        {
            "model-a": _StatusCodeError("bad request", 400),
            "model-b": ValueError("invalid input"),
        }
    )
    breaker = FakeCircuitBreaker()
    service = FallbackService(llm, breaker)

    with pytest.raises(AllFallbacksFailedError) as exc_info:
        await _collect(service, ["model-a", "model-b"])

    assert exc_info.value.attempted == ["model-a", "model-b"]
    assert breaker.failures == []


async def test_partial_stream_non_breaker_error_raises_partial_without_tripping_breaker() -> None:
    cause = _StatusCodeError("context length exceeded", 400)
    llm = FakeLlmProvider({"model-a": ["부분", cause], "model-b": ["호출금지"]})
    breaker = FakeCircuitBreaker()
    service = FallbackService(llm, breaker)

    emitted: list[StreamChunk] = []
    messages = [LlmMessage(role="user", content="hi")]

    with pytest.raises(PartialStreamFailedError) as exc_info:
        async for chunk in service.stream_with_fallback(messages, ["model-a", "model-b"]):
            emitted.append(chunk)

    assert [(c.model, c.token) for c in emitted] == [("model-a", "부분")]
    assert llm.called_models == ["model-a"]
    assert breaker.failures == []
    assert exc_info.value.model == "model-a"
    assert exc_info.value.attempted == ["model-a"]
    assert exc_info.value.cause is cause


@pytest.mark.parametrize(
    "error",
    [
        _StatusCodeError("request timeout", 408),
        _StatusCodeError("rate limit", 429),
        _StatusCodeError("model not found", 404),
        _StatusCodeError("internal server error", 500),
        _ResponseStatusError("service unavailable", 503),
        _CodeError("bad gateway", 502),
        TimeoutError("timed out"),
        ConnectionError("connection refused"),
        RuntimeError("unexpected failure"),
        _CodeError("bool code ignored", True),
    ],
)
async def test_transient_and_infra_errors_trip_breaker_and_fallback(error: Exception) -> None:
    llm = FakeLlmProvider({"model-a": error, "model-b": ["정상"]})
    breaker = FakeCircuitBreaker()
    service = FallbackService(llm, breaker)

    result = await _collect(service, ["model-a", "model-b"])

    assert result == [("model-b", "정상")]
    assert breaker.failures == ["model-a"]
    assert breaker.successes == ["model-b"]


async def test_cyclic_error_chain_does_not_hang() -> None:
    err_a = RuntimeError("a")
    err_b = RuntimeError("b")
    err_a.__cause__ = err_b
    err_b.__cause__ = err_a

    llm = FakeLlmProvider({"model-a": err_a, "model-b": ["정상"]})
    breaker = FakeCircuitBreaker()
    service = FallbackService(llm, breaker)

    result = await _collect(service, ["model-a", "model-b"])

    assert result == [("model-b", "정상")]
    assert breaker.failures == ["model-a"]


async def test_cancelled_error_from_can_call_is_propagated() -> None:
    llm = FakeLlmProvider({"model-a": ["응답"]})
    breaker = _FaultyBreaker(can_call_error=asyncio.CancelledError())
    service = FallbackService(llm, breaker)

    with pytest.raises(asyncio.CancelledError):
        await _collect(service, ["model-a"])


async def test_cancelled_error_from_record_success_is_propagated() -> None:
    llm = FakeLlmProvider({"model-a": ["응답"]})
    breaker = _FaultyBreaker(record_success_error=asyncio.CancelledError())
    service = FallbackService(llm, breaker)

    with pytest.raises(asyncio.CancelledError):
        await _collect(service, ["model-a"])


async def test_cancelled_error_from_record_failure_is_propagated() -> None:
    llm = FakeLlmProvider({"model-a": RuntimeError("upstream")})
    breaker = _FaultyBreaker(record_failure_error=asyncio.CancelledError())
    service = FallbackService(llm, breaker)

    with pytest.raises(asyncio.CancelledError):
        await _collect(service, ["model-a"])


async def test_stream_with_fallback_early_aclose_closes_provider_without_breaker() -> None:
    aclose_calls = 0
    yielded: list[str] = []

    class _TrackedStream:
        def __init__(self) -> None:
            self._tokens = ["t1", "t2", "t3"]
            self._idx = 0

        def __aiter__(self) -> "_TrackedStream":
            return self

        async def __anext__(self) -> str:
            if self._idx >= len(self._tokens):
                raise StopAsyncIteration
            tok = self._tokens[self._idx]
            self._idx += 1
            yielded.append(tok)
            return tok

        async def aclose(self) -> None:
            nonlocal aclose_calls
            aclose_calls += 1

    class _TrackedProvider:
        def stream(
            self, messages: list[LlmMessage], options: LlmOptions | None = None
        ) -> _TrackedStream:
            return _TrackedStream()

    breaker = FakeCircuitBreaker()
    service = FallbackService(_TrackedProvider(), breaker)
    stream = service.stream_with_fallback([LlmMessage(role="user", content="hi")], ["model-a"])

    first = await anext(stream)
    await stream.aclose()  # type: ignore[attr-defined]

    assert first.token == "t1"
    assert yielded == ["t1"]
    assert aclose_calls == 1
    assert breaker.failures == []
    assert breaker.successes == []


async def test_stream_with_fallback_handles_missing_aclose_and_isolates_aclose_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _NoAcloseStream:
        def __init__(self) -> None:
            self._tokens = ["a", "b"]
            self._idx = 0

        def __aiter__(self) -> "_NoAcloseStream":
            return self

        async def __anext__(self) -> str:
            if self._idx >= len(self._tokens):
                raise StopAsyncIteration
            tok = self._tokens[self._idx]
            self._idx += 1
            return tok

    class _NoAcloseProvider:
        def stream(
            self, messages: list[LlmMessage], options: LlmOptions | None = None
        ) -> _NoAcloseStream:
            return _NoAcloseStream()

    breaker = FakeCircuitBreaker()
    service = FallbackService(_NoAcloseProvider(), breaker)
    assert await _collect(service, ["model-a"]) == [("model-a", "a"), ("model-a", "b")]
    assert breaker.successes == ["model-a"]

    class _FailingAcloseStream(_NoAcloseStream):
        async def aclose(self) -> None:
            raise RuntimeError("socket already closed")

    class _FailingAcloseProvider:
        def stream(
            self, messages: list[LlmMessage], options: LlmOptions | None = None
        ) -> _FailingAcloseStream:
            return _FailingAcloseStream()

    breaker_err = FakeCircuitBreaker()
    service_err = FallbackService(_FailingAcloseProvider(), breaker_err)
    with caplog.at_level(logging.WARNING):
        assert await _collect(service_err, ["model-a"]) == [("model-a", "a"), ("model-a", "b")]
    assert breaker_err.successes == ["model-a"]
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    cause = RuntimeError("mid-stream disconnect")

    class _PartialFailWithFailingAcloseStream:
        def __init__(self) -> None:
            self._step = 0

        def __aiter__(self) -> "_PartialFailWithFailingAcloseStream":
            return self

        async def __anext__(self) -> str:
            if self._step == 0:
                self._step = 1
                return "부분"
            raise cause

        async def aclose(self) -> None:
            raise RuntimeError("socket already closed")

    class _PartialFailProvider:
        def stream(
            self, messages: list[LlmMessage], options: LlmOptions | None = None
        ) -> _PartialFailWithFailingAcloseStream:
            return _PartialFailWithFailingAcloseStream()

    breaker_partial = FakeCircuitBreaker()
    service_partial = FallbackService(_PartialFailProvider(), breaker_partial)
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(PartialStreamFailedError) as exc_info:
        await _collect(service_partial, ["model-a", "model-b"])
    assert exc_info.value.cause is cause
    assert breaker_partial.failures == ["model-a"]
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    class _CancelledAcloseStream(_NoAcloseStream):
        async def aclose(self) -> None:
            raise asyncio.CancelledError()

    class _CancelledAcloseProvider:
        def stream(
            self, messages: list[LlmMessage], options: LlmOptions | None = None
        ) -> _CancelledAcloseStream:
            return _CancelledAcloseStream()

    service_cancel = FallbackService(_CancelledAcloseProvider(), FakeCircuitBreaker())
    with pytest.raises(asyncio.CancelledError):
        await _collect(service_cancel, ["model-a"])


async def test_langchain_provider_stream_closes_raw_stream_and_isolates_aclose_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    aclose_calls = 0

    class _TrackedRawStream:
        def __init__(self, *, aclose_error: BaseException | None = None) -> None:
            self._items = [SimpleNamespace(content="하나"), SimpleNamespace(content="둘")]
            self._idx = 0
            self._aclose_error = aclose_error

        def __aiter__(self) -> "_TrackedRawStream":
            return self

        async def __anext__(self) -> SimpleNamespace:
            if self._idx >= len(self._items):
                raise StopAsyncIteration
            item = self._items[self._idx]
            self._idx += 1
            return item

        async def aclose(self) -> None:
            nonlocal aclose_calls
            aclose_calls += 1
            if self._aclose_error is not None:
                raise self._aclose_error

    class _NoAcloseRawStream:
        def __init__(self) -> None:
            self._done = False

        def __aiter__(self) -> "_NoAcloseRawStream":
            return self

        async def __anext__(self) -> SimpleNamespace:
            if self._done:
                raise StopAsyncIteration
            self._done = True
            return SimpleNamespace(content="ok")

    messages = [LlmMessage(role="user", content="hi")]

    # 1) 조기 aclose 시 raw_stream.aclose() 호출
    provider = LangChainLlmProvider(
        lambda _opts: SimpleNamespace(astream=lambda _m: _TrackedRawStream())  # type: ignore[arg-type,return-value]
    )
    stream = provider.stream(messages)
    assert await anext(stream) == "하나"
    await stream.aclose()  # type: ignore[attr-defined]
    assert aclose_calls == 1

    # 2) aclose 메서드 없는 이터레이터 하위 호환
    provider_no_close = LangChainLlmProvider(
        lambda _opts: SimpleNamespace(astream=lambda _m: _NoAcloseRawStream())  # type: ignore[arg-type,return-value]
    )
    assert [t async for t in provider_no_close.stream(messages)] == ["ok"]

    # 3) aclose() 일반 예외 격리 + 경고 로그
    provider_err = LangChainLlmProvider(
        lambda _opts: SimpleNamespace(
            astream=lambda _m: _TrackedRawStream(aclose_error=RuntimeError("socket already closed"))
        )  # type: ignore[arg-type,return-value]
    )
    with caplog.at_level(logging.WARNING):
        assert [t async for t in provider_err.stream(messages)] == ["하나", "둘"]
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    # 4) aclose() CancelledError 전파
    provider_cancel = LangChainLlmProvider(
        lambda _opts: SimpleNamespace(
            astream=lambda _m: _TrackedRawStream(aclose_error=asyncio.CancelledError())
        )  # type: ignore[arg-type,return-value]
    )
    with pytest.raises(asyncio.CancelledError):
        _ = [t async for t in provider_cancel.stream(messages)]
