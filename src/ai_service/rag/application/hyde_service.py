import logging
import re
from typing import Any

from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.schemas import GatewayCallCommand, LlmMessage
from ai_service.rag.application.cancellation import (
    collect_stream_with_cancel,
    is_cancelled_requested,
)
from ai_service.rag.application.command.agentic_ask_command import CancelCheckCallback

logger = logging.getLogger(__name__)

HYDE_FEATURE = "rag-hyde"
DEFAULT_TENANT = "default"
MIN_QUERY_WORDS = 3
MAX_QUERY_WORDS = 10

_WHITESPACE_PATTERN = re.compile(r"\s+")


class HydeService:
    def __init__(self, llm_gateway: LlmGatewayService | Any) -> None:
        self._llm_gateway = llm_gateway

    def _get_word_count(self, text: str) -> int:
        space_words = _WHITESPACE_PATTERN.split(text.strip())
        if len(space_words) == 1:
            return -(-len(re.sub(r"\s", "", text)) // 3)
        return len(space_words)

    def should_apply(self, question: str) -> bool:
        trimmed = question.strip()
        if not trimmed:
            return False
        word_count = self._get_word_count(trimmed)
        return MIN_QUERY_WORDS <= word_count <= MAX_QUERY_WORDS

    async def generate_hypothetical_document(
        self,
        question: str,
        tenant: str | None = None,
        is_cancelled: CancelCheckCallback | None = None,
    ) -> str | None:
        if not self.should_apply(question):
            return None
        try:
            hypothetical, cancelled = await self._generate_hypothetical_with_cancel(
                question, tenant=tenant, is_cancelled=is_cancelled
            )
        except Exception:
            logger.warning(
                "HyDE 가설 문서 생성에 실패하여 기본 검색으로 폴백합니다.",
                exc_info=True,
            )
            return None

        if cancelled:
            return None

        if not hypothetical:
            logger.warning("HyDE 가설 문서 응답이 비어 있어 기본 검색으로 폴백합니다.")
            return None

        return hypothetical

    async def generate_hypothetical(
        self,
        question: str,
        tenant: str | None = None,
        is_cancelled: CancelCheckCallback | None = None,
    ) -> str:
        hypothetical, _cancelled = await self._generate_hypothetical_with_cancel(
            question, tenant=tenant, is_cancelled=is_cancelled
        )
        return hypothetical

    async def _generate_hypothetical_with_cancel(
        self,
        question: str,
        tenant: str | None = None,
        is_cancelled: CancelCheckCallback | None = None,
    ) -> tuple[str, bool]:
        if await is_cancelled_requested(is_cancelled, context="HydeService"):
            return "", True

        messages = [
            LlmMessage(
                role="system",
                content=(
                    "다음 질문에 대해 간결하고 사실적인 답변을 2-3문장으로 작성하세요. "
                    "이 답변은 문서 검색 쿼리로 활용됩니다."
                ),
            ),
            LlmMessage(role="user", content=question),
        ]

        command = GatewayCallCommand(
            messages=messages,
            feature=HYDE_FEATURE,
            tenant=tenant or DEFAULT_TENANT,
        )
        raw, cancelled = await collect_stream_with_cancel(
            self._llm_gateway.stream(command),
            is_cancelled=is_cancelled,
            context="HydeService",
        )
        if cancelled:
            return "", True
        return raw.strip(), False


__all__ = [
    "DEFAULT_TENANT",
    "HYDE_FEATURE",
    "HydeService",
    "MAX_QUERY_WORDS",
    "MIN_QUERY_WORDS",
]
