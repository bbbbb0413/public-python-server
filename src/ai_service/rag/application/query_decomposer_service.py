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

QUERY_DECOMPOSE_FEATURE = "rag-query-decompose"
DEFAULT_TENANT = "default"
MAX_SUB_QUERIES = 3
COMPOUND_INDICATORS = [
    "그리고",
    "또한",
    "아울러",
    "뿐만 아니라",
    "더불어",
    "and also",
    "additionally",
    "furthermore",
    "moreover",
]

_LEADING_DASH_PATTERN = re.compile(r"^-\s*")


class QueryDecomposer:
    def __init__(self, llm_gateway: LlmGatewayService | Any) -> None:
        self._llm_gateway = llm_gateway

    def should_decompose(self, question: str) -> bool:
        lower = question.lower()
        has_compound = any(indicator in lower for indicator in COMPOUND_INDICATORS)
        multiple_questions = question.count("?") > 1
        return has_compound or multiple_questions

    async def decompose(
        self,
        question: str,
        tenant: str | None = None,
        is_cancelled: CancelCheckCallback | None = None,
    ) -> list[str]:
        if not question.strip():
            return []
        if await is_cancelled_requested(is_cancelled, context="QueryDecomposer"):
            return []

        messages = [
            LlmMessage(
                role="user",
                content=(
                    f"다음 복합 질문을 최대 {MAX_SUB_QUERIES}개의 독립적인 단순 질문으로 "
                    "분해하세요.\n"
                    '각 질문을 새 줄에 "- "로 시작하여 나열하세요. 질문만 출력하세요.\n\n'
                    f"질문: {question}"
                ),
            )
        ]

        command = GatewayCallCommand(
            messages=messages,
            feature=QUERY_DECOMPOSE_FEATURE,
            tenant=tenant or DEFAULT_TENANT,
        )

        try:
            raw_text, cancelled = await collect_stream_with_cancel(
                self._llm_gateway.stream(command),
                is_cancelled=is_cancelled,
                context="QueryDecomposer",
            )
        except Exception:
            logger.warning(
                "복합 질문 분해에 실패하여 단일 원문 검색으로 폴백합니다.",
                exc_info=True,
            )
            return []

        if cancelled:
            return []

        raw = raw_text.strip()
        sub_queries = [_LEADING_DASH_PATTERN.sub("", line).strip() for line in raw.split("\n")]
        sub_queries = [line for line in sub_queries if line][:MAX_SUB_QUERIES]

        if not sub_queries:
            logger.warning(
                "복합 질문 분해 응답에서 유효한 서브쿼리를 추출하지 못해 "
                "단일 원문 검색으로 폴백합니다."
            )
            return []

        return sub_queries


__all__ = [
    "COMPOUND_INDICATORS",
    "DEFAULT_TENANT",
    "MAX_SUB_QUERIES",
    "QUERY_DECOMPOSE_FEATURE",
    "QueryDecomposer",
]
