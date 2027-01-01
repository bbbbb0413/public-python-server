import asyncio
import inspect
import logging
from collections import deque
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any

from ai_service.llm_gateway.schemas import LlmMessage, LlmOptions

logger = logging.getLogger(__name__)


async def _safe_aclose(stream: Any, model: str) -> None:
    aclose = getattr(stream, "aclose", None)
    if not callable(aclose):
        return
    try:
        result = aclose()
        if inspect.isawaitable(result):
            await result
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.warning(
            "FallbackService 하위 프로바이더 스트림 종료 실패 (무시하고 계속 진행): model=%s",
            model,
            exc_info=True,
        )

NON_BREAKER_STATUS_CODES: frozenset[int] = frozenset({400, 401, 403, 422})
_MAX_ERROR_CHAIN_DEPTH = 5


def _as_http_status(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and 100 <= value <= 599:
        return value
    return None


def _extract_http_status_code(exc: BaseException) -> int | None:
    visited: set[int] = set()
    queue: deque[tuple[BaseException, int]] = deque([(exc, 0)])

    while queue:
        current, depth = queue.popleft()
        obj_id = id(current)
        if obj_id in visited:
            continue
        visited.add(obj_id)

        response = getattr(current, "response", None)
        candidates = (
            getattr(current, "status_code", None),
            getattr(response, "status_code", None) if response is not None else None,
            getattr(current, "code", None),
        )
        for candidate in candidates:
            status = _as_http_status(candidate)
            if status is not None:
                return status

        if depth < _MAX_ERROR_CHAIN_DEPTH:
            for linked in (current.__cause__, current.__context__):
                if linked is not None and id(linked) not in visited:
                    queue.append((linked, depth + 1))

    return None


def _should_trip_breaker(exc: Exception) -> bool:
    status_code = _extract_http_status_code(exc)
    if status_code is not None:
        return status_code not in NON_BREAKER_STATUS_CODES
    if isinstance(exc, (ValueError, TypeError)):
        return False
    return True


class AllFallbacksFailedError(Exception):
    def __init__(self, attempted: list[str], message: str | None = None) -> None:
        super().__init__(message or f"모든 폴백 실패. 시도: {' → '.join(attempted)}")
        self.attempted = list(attempted)


class PartialStreamFailedError(AllFallbacksFailedError):
    def __init__(
        self,
        model: str,
        attempted: list[str],
        cause: Exception | None = None,
    ) -> None:
        super().__init__(
            attempted,
            message=f"모델 {model} 스트리밍 도중 실패 (시도: {' → '.join(attempted)})",
        )
        self.model = model
        self.cause = cause


@dataclass(frozen=True)
class StreamChunk:
    model: str
    token: str | None = None
    attempted: tuple[str, ...] = ()


class FallbackService:
    def __init__(self, llm: Any, breaker: Any) -> None:
        self._llm = llm
        self._breaker = breaker

    async def stream_with_fallback(
        self,
        messages: list[LlmMessage],
        chain: Sequence[str],
        options: LlmOptions | None = None,
    ) -> AsyncIterator[StreamChunk]:
        attempted: list[str] = []

        for model in chain:
            if not await self._safe_can_call(model):
                logger.warning("서킷 브레이커 차단으로 모델 스킵: %s", model)
                continue

            attempted.append(model)
            model_options = self._override_model(options, model)
            yielded = False
            provider_stream: Any = None

            try:
                provider_stream = self._llm.stream(messages, model_options)
                async for token in provider_stream:
                    yielded = True
                    yield StreamChunk(model=model, token=token, attempted=tuple(attempted))
            except Exception as e:  # noqa: BLE001
                if _should_trip_breaker(e):
                    logger.error("모델 %s 호출 실패: %s", model, e)
                    await self._safe_record_failure(model)
                else:
                    logger.warning("모델 %s 비일시적 오류 발생(서킷 브레이커 미누적): %s", model, e)
                if yielded:
                    raise PartialStreamFailedError(model, attempted, cause=e) from e
            else:
                await self._safe_record_success(model)
                return
            finally:
                if provider_stream is not None:
                    await _safe_aclose(provider_stream, model)

        raise AllFallbacksFailedError(attempted)

    async def _safe_can_call(self, model: str) -> bool:
        try:
            return bool(await self._breaker.can_call(model))
        except Exception as e:  # noqa: BLE001 - 서킷 브레이커 장애 시 Fail-Open으로 진행
            logger.error("서킷 브레이커 can_call 실패(%s), Fail-Open으로 진행: %s", model, e)
            return True

    async def _safe_record_success(self, model: str) -> None:
        try:
            await self._breaker.record_success(model)
        except Exception as e:  # noqa: BLE001 - 완료된 스트림 보존
            logger.error("서킷 브레이커 record_success 실패(%s): %s", model, e)

    async def _safe_record_failure(self, model: str) -> None:
        try:
            await self._breaker.record_failure(model)
        except Exception as e:  # noqa: BLE001 - 다음 폴백 및 원본 예외 보존
            logger.error("서킷 브레이커 record_failure 실패(%s): %s", model, e)

    @staticmethod
    def _override_model(options: LlmOptions | None, model: str) -> LlmOptions:
        if options is None:
            return LlmOptions(model=model)
        return LlmOptions(
            model=model,
            temperature=options.temperature,
            max_tokens=options.max_tokens,
            stream=options.stream,
        )


__all__ = [
    "AllFallbacksFailedError",
    "FallbackService",
    "NON_BREAKER_STATUS_CODES",
    "PartialStreamFailedError",
    "StreamChunk",
]
