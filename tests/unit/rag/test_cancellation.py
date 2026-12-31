import asyncio
import logging
from collections.abc import AsyncIterator

import pytest

from ai_service.rag.application.cancellation import (
    collect_stream_with_cancel,
    is_cancelled_requested,
)
from ai_service.rag.application.command.hybrid_search_command import HybridSearchCommand


class TrackingAsyncStream:
    def __init__(
        self,
        tokens: list[str],
        *,
        on_yield: list[str] | None = None,
        after_first_token: object | None = None,
        error_on_index: tuple[int, BaseException] | None = None,
    ) -> None:
        self._tokens = tokens
        self._index = 0
        self.pulled: list[str] = on_yield if on_yield is not None else []
        self._after_first_token = after_first_token
        self._error_on_index = error_on_index
        self.closed = False

    def __aiter__(self) -> "TrackingAsyncStream":
        return self

    async def __anext__(self) -> str:
        if self._error_on_index is not None and self._index == self._error_on_index[0]:
            raise self._error_on_index[1]
        if self._index >= len(self._tokens):
            raise StopAsyncIteration
        token = self._tokens[self._index]
        self._index += 1
        self.pulled.append(token)
        if self._index == 1 and callable(self._after_first_token):
            self._after_first_token()
        return token

    async def aclose(self) -> None:
        self.closed = True


class PlainAsyncStream:
    def __init__(self, tokens: list[str]) -> None:
        self._iter = iter(tokens)

    def __aiter__(self) -> "PlainAsyncStream":
        return self

    async def __anext__(self) -> str:
        try:
            return next(self._iter)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


class TestIsCancelledRequested:
    async def test_콜백이_None이면_False를_반환한다(self) -> None:
        assert await is_cancelled_requested(None, context="Test") is False

    @pytest.mark.parametrize("expected", [False, True])
    async def test_동기_및_비동기_콜백의_불리언_결과를_반환한다(self, expected: bool) -> None:
        def sync_cb() -> bool:
            return expected

        async def async_cb() -> bool:
            return expected

        assert await is_cancelled_requested(sync_cb, context="Test") is expected
        assert await is_cancelled_requested(async_cb, context="Test") is expected

    async def test_일반_예외는_WARNING_로그_후_False를_반환한다(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def failing_cb() -> bool:
            raise RuntimeError("redis timeout")

        with caplog.at_level(logging.WARNING):
            result = await is_cancelled_requested(failing_cb, context="HybridSearchUseCase")

        assert result is False
        warning_messages = [
            record.getMessage()
            for record in caplog.records
            if record.levelno == logging.WARNING
        ]
        assert any(
            "HybridSearchUseCase" in msg and "취소 여부 확인 실패" in msg
            for msg in warning_messages
        )

    async def test_CancelledError는_삼키지_않고_전파한다(self) -> None:
        async def cancelling_cb() -> bool:
            raise asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await is_cancelled_requested(cancelling_cb, context="Test")


class TestCollectStreamWithCancel:
    async def test_정상_완료_시_전체_토큰을_결합하고_스트림을_정리한다(self) -> None:
        stream = TrackingAsyncStream(["안녕", " ", "하세요"])

        text, cancelled = await collect_stream_with_cancel(
            stream, is_cancelled=lambda: False, context="Test"
        )

        assert text == "안녕 하세요"
        assert cancelled is False
        assert stream.pulled == ["안녕", " ", "하세요"]
        assert stream.closed is True

    async def test_첫_토큰_후_취소_전환_시_나머지_토큰을_소비하지_않고_aclose를_호출한다(
        self,
    ) -> None:
        flag = False

        def mark_cancelled() -> None:
            nonlocal flag
            flag = True

        stream = TrackingAsyncStream(["tok1", "tok2", "tok3"], after_first_token=mark_cancelled)

        text, cancelled = await collect_stream_with_cancel(
            stream, is_cancelled=lambda: flag, context="Test"
        )

        assert text == ""
        assert cancelled is True
        assert stream.pulled == ["tok1"]
        assert stream.closed is True

    async def test_콜백이_CancelledError를_던지면_전파하고_finally에서_aclose를_호출한다(
        self,
    ) -> None:
        async def cancelling_cb() -> bool:
            raise asyncio.CancelledError()

        stream = TrackingAsyncStream(["tok1", "tok2"])

        with pytest.raises(asyncio.CancelledError):
            await collect_stream_with_cancel(stream, is_cancelled=cancelling_cb, context="Test")

        assert stream.closed is True

    async def test_콜백_일반_예외는_Fail_Open으로_경고_후_전체_스트림을_완료한다(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def broken_cb() -> bool:
            raise RuntimeError("redis timeout")

        stream = TrackingAsyncStream(["A", "B"])

        with caplog.at_level(logging.WARNING):
            text, cancelled = await collect_stream_with_cancel(
                stream, is_cancelled=broken_cb, context="TestService"
            )

        assert text == "AB"
        assert cancelled is False
        assert stream.closed is True
        assert any(record.levelno == logging.WARNING for record in caplog.records)

    async def test_스트림_예외_발생_시에도_finally에서_aclose를_호출한다(self) -> None:
        stream = TrackingAsyncStream(
            ["tok1", "tok2"],
            error_on_index=(1, RuntimeError("stream boom")),
        )

        with pytest.raises(RuntimeError, match="stream boom"):
            await collect_stream_with_cancel(stream, is_cancelled=None, context="Test")

        assert stream.closed is True

    async def test_aclose가_없는_비동기_이터레이터도_안전하게_소비한다(self) -> None:
        stream: AsyncIterator[str] = PlainAsyncStream(["x", "y"])

        text, cancelled = await collect_stream_with_cancel(stream, is_cancelled=None)

        assert text == "xy"
        assert cancelled is False


class TestHybridSearchCommand:
    def test_기본_3인자_생성_및_동등성_비교가_하위_호환된다(self) -> None:
        cmd_default = HybridSearchCommand("질문", 5, False)
        cmd_explicit_none = HybridSearchCommand("질문", 5, False, is_cancelled=None)

        assert cmd_default.is_cancelled is None
        assert cmd_default == cmd_explicit_none

    def test_is_cancelled_콜백을_보관한다(self) -> None:
        cb = lambda: True  # noqa: E731
        cmd = HybridSearchCommand("질문", 10, True, is_cancelled=cb)

        assert cmd.is_cancelled is cb
