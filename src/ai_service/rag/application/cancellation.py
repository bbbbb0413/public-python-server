import asyncio
import inspect
import logging
from collections.abc import AsyncIterator

from ai_service.rag.application.command.agentic_ask_command import CancelCheckCallback

logger = logging.getLogger(__name__)


async def is_cancelled_requested(
    callback: CancelCheckCallback | None,
    context: str = "",
) -> bool:
    if callback is None:
        return False
    try:
        res = callback()
        if inspect.isawaitable(res):
            return bool(await res)
        return bool(res)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.warning(
            "%s 취소 여부 확인 실패 (정상 진행)",
            context or "RAG",
            exc_info=True,
        )
        return False


async def collect_stream_with_cancel(
    stream: AsyncIterator[str],
    is_cancelled: CancelCheckCallback | None = None,
    context: str = "",
) -> tuple[str, bool]:
    tokens: list[str] = []
    try:
        async for token in stream:
            if await is_cancelled_requested(is_cancelled, context=context):
                return "", True
            tokens.append(token)
    finally:
        aclose = getattr(stream, "aclose", None)
        if aclose is not None:
            close_result = aclose()
            if inspect.isawaitable(close_result):
                await close_result
    return "".join(tokens), False


__all__ = [
    "collect_stream_with_cancel",
    "is_cancelled_requested",
]
