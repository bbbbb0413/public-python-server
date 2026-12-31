import logging
from typing import Any

from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.schemas import GatewayCallCommand, LlmMessage
from ai_service.rag.application.cancellation import (
    collect_stream_with_cancel,
    is_cancelled_requested,
)
from ai_service.rag.application.command.agentic_ask_command import CancelCheckCallback

logger = logging.getLogger(__name__)

QUERY_REWRITE_FEATURE = "rag-query-rewrite"
DEFAULT_TENANT = "default"
MAX_HISTORY_TURNS = 4

FOLLOW_UP_INDICATORS = [
    "이것",
    "그것",
    "저것",
    "위에서",
    "앞에서",
    "해당",
    "이 내용",
    "그 내용",
    "이거",
    "그거",
    "앞서",
    "거기",
    "여기",
    "더",
    "추가로",
    "그러면",
    "그럼",
    "방금",
    "위",
    "아래",
    " it ",
    " this ",
    " that ",
    " those ",
    " they ",
    " there ",
]


class ConversationalQueryRewriter:
    def __init__(self, llm_gateway: LlmGatewayService | Any) -> None:
        self._llm_gateway = llm_gateway

    def is_follow_up(self, question: str, history: list[dict[str, str]]) -> bool:
        if not history:
            return False
        lower = question.lower()
        return any(indicator in lower for indicator in FOLLOW_UP_INDICATORS)

    async def rewrite(
        self,
        question: str,
        history: list[dict[str, str]],
        tenant: str | None = None,
        is_cancelled: CancelCheckCallback | None = None,
    ) -> str:
        if not question.strip() or not history:
            return question
        if await is_cancelled_requested(is_cancelled, context="ConversationalQueryRewriter"):
            return question

        history_text = "\n".join(
            f"{'사용자' if turn['role'] == 'user' else '어시스턴트'}: {turn['content']}"
            for turn in history[-MAX_HISTORY_TURNS:]
        )

        messages = [
            LlmMessage(
                role="user",
                content=(
                    f"이전 대화:\n{history_text}\n\n"
                    "위 대화 맥락을 참고하여, 다음 질문을 이전 대화 없이도 이해할 수 있는 "
                    "독립적인 질문으로 재작성하세요.\n재작성된 질문만 출력하세요.\n\n"
                    f"질문: {question}"
                ),
            )
        ]

        command = GatewayCallCommand(
            messages=messages,
            feature=QUERY_REWRITE_FEATURE,
            tenant=tenant or DEFAULT_TENANT,
        )

        try:
            raw_text, cancelled = await collect_stream_with_cancel(
                self._llm_gateway.stream(command),
                is_cancelled=is_cancelled,
                context="ConversationalQueryRewriter",
            )
        except Exception:
            logger.warning(
                "대화 맥락 질문 재작성에 실패하여 원문 질문으로 폴백합니다.",
                exc_info=True,
            )
            return question

        if cancelled:
            return question

        rewritten = raw_text.strip()
        if not rewritten:
            logger.warning(
                "대화 맥락 질문 재작성 응답이 비어 있어 원문 질문으로 폴백합니다."
            )
            return question

        return rewritten


__all__ = [
    "ConversationalQueryRewriter",
    "DEFAULT_TENANT",
    "FOLLOW_UP_INDICATORS",
    "MAX_HISTORY_TURNS",
    "QUERY_REWRITE_FEATURE",
]
