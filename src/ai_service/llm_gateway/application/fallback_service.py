import logging
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any

from ai_service.llm_gateway.schemas import LlmMessage, LlmOptions

logger = logging.getLogger(__name__)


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
            if not await self._breaker.can_call(model):
                logger.warning("서킷 브레이커 차단으로 모델 스킵: %s", model)
                continue

            attempted.append(model)
            model_options = self._override_model(options, model)
            yielded = False

            try:
                async for token in self._llm.stream(messages, model_options):
                    yielded = True
                    yield StreamChunk(model=model, token=token, attempted=tuple(attempted))
                await self._breaker.record_success(model)
                return
            except Exception as e:  # noqa: BLE001
                logger.error("모델 %s 호출 실패: %s", model, e)
                await self._breaker.record_failure(model)
                if yielded:
                    raise PartialStreamFailedError(model, attempted, cause=e) from e

        raise AllFallbacksFailedError(attempted)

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
    "PartialStreamFailedError",
    "StreamChunk",
]
