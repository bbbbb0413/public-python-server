import asyncio
import json
import logging
import math
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from ai_service.core.config import Settings
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.schemas import GatewayCallCommand, LlmMessage
from ai_service.observability.repository import RagasEvaluationRepository
from ai_service.observability.schemas import (
    EVAL_MODE_HEURISTIC,
    EVAL_MODE_LLM,
    RagasEvalPayload,
    RagasEvaluation,
    RagasScores,
)

logger = logging.getLogger(__name__)

NEUTRAL_CONTEXT_PRECISION = 0.5
RAGAS_EVAL_FEATURE = "ragas-eval"
DEFAULT_TENANT = "default"

_CODE_FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_SCORE_KEYS = frozenset(
    {
        "faithfulness",
        "answerRelevancy",
        "answer_relevancy",
        "contextPrecision",
        "context_precision",
    }
)
_RAGAS_SYSTEM_PROMPT = "\n".join(
    [
        "당신은 RAG 시스템의 답변 품질을 정량 평가하는 심사자입니다.",
        "제공된 질문, 답변, 컨텍스트를 검토하고 0.0~1.0 사이의 점수를 산출하세요.",
        "부가 설명이나 마크다운 코드블록 없이 아래 형식의 JSON 객체 하나만 출력하세요.",
        '{"faithfulness": float, "answerRelevancy": float, "contextPrecision": float}',
    ]
)

LlmEvalFn = Callable[[str], Awaitable[RagasScores]]


def _scan_score_json(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    idx = 0
    length = len(text)

    while idx < length:
        start = text.find("{", idx)
        if start == -1:
            return None
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue

        if isinstance(obj, dict) and obj.keys() & _SCORE_KEYS:
            return obj
        idx = end

    return None


def _extract_score_field(parsed: dict[str, Any], *keys: str) -> float:
    for key in keys:
        if key in parsed:
            value = parsed[key]
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"RAGAS 점수 타입 오류 ({key}): {value!r}")
            score = float(value)
            if not math.isfinite(score) or score < 0.0 or score > 1.0:
                raise ValueError(f"RAGAS 점수 범위 이탈 ({key}): {score!r}")
            return score
    raise ValueError(f"RAGAS 필수 점수 필드 누락: {'/'.join(keys)}")


class RagasEvalService:
    """RAGAS 스타일 답변 품질 평가.

    LLM 평가(``llm_eval`` 또는 ``llm_gateway``)가 사용 가능하지 않으면 휴리스틱 점수로 폴백한다.
    테스트에서는 ``llm_eval`` 또는 가짜 ``llm_gateway``를 주입해 외부 호출 없이 검증한다.
    """

    def __init__(
        self,
        repo: RagasEvaluationRepository | Any,
        settings: Settings,
        llm_eval: LlmEvalFn | None = None,
        llm_gateway: LlmGatewayService | Any | None = None,
    ) -> None:
        self._repo = repo
        self._llm_eval = llm_eval
        if llm_eval is None and settings.ragas_llm_eval_enabled:
            if llm_gateway is not None:
                self._llm_eval = self._build_gateway_llm_eval(llm_gateway)
            else:
                logger.warning(
                    "RAGAS LLM 평가가 활성화되었으나 llm_gateway가 주입되지 않았습니다 "
                    "(휴리스틱으로 폴백)"
                )

    @classmethod
    def _build_gateway_llm_eval(cls, llm_gateway: LlmGatewayService | Any) -> LlmEvalFn:
        async def _invoke(prompt: str) -> RagasScores:
            messages = [
                LlmMessage(role="system", content=_RAGAS_SYSTEM_PROMPT),
                LlmMessage(role="user", content=prompt),
            ]
            collected = [
                token
                async for token in llm_gateway.stream(
                    GatewayCallCommand(
                        messages=messages,
                        feature=RAGAS_EVAL_FEATURE,
                        tenant=DEFAULT_TENANT,
                    )
                )
            ]
            return cls._parse_llm_scores("".join(collected))

        return _invoke

    @staticmethod
    def _extract_json_dict(raw: str) -> dict[str, Any] | None:
        for match in _CODE_FENCE_PATTERN.finditer(raw):
            extracted = _scan_score_json(match.group(1))
            if extracted is not None:
                return extracted
        return _scan_score_json(raw)

    @classmethod
    def _parse_llm_scores(cls, raw: str) -> RagasScores:
        parsed = cls._extract_json_dict(raw)
        if parsed is None:
            raise ValueError(f"RAGAS LLM 응답에서 JSON 객체를 찾을 수 없습니다: {raw!r}")

        faithfulness = _extract_score_field(parsed, "faithfulness")
        answer_relevancy = _extract_score_field(parsed, "answerRelevancy", "answer_relevancy")
        context_precision = _extract_score_field(parsed, "contextPrecision", "context_precision")
        return RagasScores(
            faithfulness=faithfulness,
            answer_relevancy=answer_relevancy,
            context_precision=context_precision,
        )

    async def evaluate(self, payload: RagasEvalPayload) -> None:
        eval_mode = EVAL_MODE_HEURISTIC
        if self._llm_eval is not None:
            try:
                scores = await self._score_llm(payload)
                eval_mode = EVAL_MODE_LLM
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - LLM 평가 실패 시 휴리스틱 폴백
                logger.warning("RAGAS LLM 평가 실패 (휴리스틱 폴백): %s", e)
                scores = self._score_heuristic(payload)
                eval_mode = EVAL_MODE_HEURISTIC
        else:
            scores = self._score_heuristic(payload)

        await self._repo.persist(
            RagasEvaluation(
                trace_id=payload.trace_id,
                question=payload.question,
                faithfulness=scores.faithfulness,
                answer_relevancy=scores.answer_relevancy,
                context_precision=scores.context_precision,
                sampled_at=datetime.now(UTC),
                answer=payload.answer,
                contexts=payload.contexts,
                eval_mode=eval_mode,
            )
        )

    async def _score_llm(self, payload: RagasEvalPayload) -> RagasScores:
        if self._llm_eval is None:
            raise RuntimeError("llm_eval이 초기화되지 않았습니다.")
        contexts_text = "\n".join(f"[{i + 1}] {c}" for i, c in enumerate(payload.contexts))
        prompt = f"""아래 질문, 답변, 컨텍스트를 평가하여 0~1 사이의 점수를 반환하세요.

질문: {payload.question}
답변: {payload.answer}
컨텍스트:
{contexts_text}

평가 기준:
- faithfulness: 답변이 컨텍스트 사실에 기반하는 정도 (0=전혀 없음, 1=완전히 기반)
- answerRelevancy: 답변이 질문에 관련된 정도 (0=무관, 1=완전히 관련)
- contextPrecision: 컨텍스트가 질문 답변에 적합한 정도 (0=무관, 1=완전히 적합)"""
        return await self._llm_eval(prompt)

    def _score_heuristic(self, payload: RagasEvalPayload) -> RagasScores:
        return RagasScores(
            faithfulness=self._score_faithfulness(payload.answer, payload.contexts),
            answer_relevancy=self._score_answer_relevancy(payload.answer, payload.question),
            context_precision=self._score_context_precision(payload.contexts),
        )

    @staticmethod
    def _score_faithfulness(answer: str, contexts: list[str]) -> float:
        if not answer or not contexts:
            return 0.0
        total_length = sum(len(c) for c in contexts)
        if total_length == 0:
            return 0.0
        words = [w for w in answer.split(" ") if len(w) > 2]
        overlap = sum(1 for c in contexts if any(w in c for w in words))
        return min(overlap / len(contexts), 1.0)

    @staticmethod
    def _score_answer_relevancy(answer: str, question: str) -> float:
        if not answer or not question:
            return 0.0
        question_words = set(question.lower().split())
        answer_words = answer.lower().split()
        matched = sum(1 for w in answer_words if w in question_words)
        return min(matched / max(len(question_words), 1), 1.0)

    @staticmethod
    def _score_context_precision(contexts: list[str]) -> float:
        if not contexts:
            return 0.0
        return NEUTRAL_CONTEXT_PRECISION


__all__ = [
    "DEFAULT_TENANT",
    "LlmEvalFn",
    "NEUTRAL_CONTEXT_PRECISION",
    "RAGAS_EVAL_FEATURE",
    "RagasEvalService",
]
