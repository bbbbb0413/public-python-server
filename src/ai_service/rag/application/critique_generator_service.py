import json
import logging
import math
import re
from typing import Any

from ai_service.core.config import Settings
from ai_service.knowledge.schemas import SimilaritySearchResult
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.schemas import GatewayCallCommand, LlmMessage
from ai_service.rag.application.cancellation import (
    collect_stream_with_cancel,
    is_cancelled_requested,
)
from ai_service.rag.application.command.agentic_ask_command import CancelCheckCallback
from ai_service.rag.schemas import Critique

logger = logging.getLogger(__name__)

CRITIQUE_PROMPT_NAME = "rag-critique"
DEFAULT_TENANT = "default"
MAX_CONTEXT_CHUNKS = 12
MAX_CHUNK_TEXT_CHARS = 1600
MAX_TOTAL_CONTEXT_CHARS = 12_000
_CRITIQUE_KEYS = frozenset({"answered", "missing", "nextQuery", "confidence"})
_CODE_FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return f"{text[: max_chars - 3]}..."


def _scan_critique_json(text: str) -> dict[str, Any] | None:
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

        if isinstance(obj, dict) and obj.keys() & _CRITIQUE_KEYS:
            return obj
        idx = end

    return None


class CritiqueGeneratorService:
    def __init__(self, llm_gateway: LlmGatewayService, settings: Settings | None = None) -> None:
        self._llm_gateway = llm_gateway

    async def generate(
        self,
        question: str,
        answer: str,
        chunks: list[SimilaritySearchResult],
        tenant: str | None = None,
        is_cancelled: CancelCheckCallback | None = None,
    ) -> Critique:
        if not chunks or not answer or not answer.strip():
            return self._fallback_critique()

        return await self._generate_with_stream(
            question, answer, chunks, tenant, is_cancelled=is_cancelled
        )

    async def _generate_with_stream(
        self,
        question: str,
        answer: str,
        chunks: list[SimilaritySearchResult],
        tenant: str | None,
        is_cancelled: CancelCheckCallback | None = None,
    ) -> Critique:
        if await is_cancelled_requested(is_cancelled, context="CritiqueGeneratorService"):
            return self._fallback_critique()

        context_summary = self._build_context_summary(chunks)

        system_prompt = "\n".join(
            [
                "당신은 RAG 시스템의 답변 품질을 평가하는 전문가입니다.",
                "제공된 질문, [출처 N] 형식의 검색된 컨텍스트, 생성된 답변을 비교해 "
                "아래 기준으로 평가하고 JSON 객체만 출력하세요.",
                "- answered (bool): 답변이 [출처 N] 컨텍스트 근거를 바탕으로 "
                "질문의 핵심 요구를 충족했는지 여부.",
                "- confidence (float, 0.0~1.0): 답변 내용이 컨텍스트의 사실 근거와 "
                "일치하는 정도 (충분·정확: 0.8~1.0, 일부 누락·모호: 0.4~0.7, "
                "근거 부족·불일치: 0.0~0.3).",
                "- missing (list[string]): 답변이나 컨텍스트에서 누락된 구체적 질문 항목만 기재. "
                "'검색 결과 부족', '정보 없음' 같은 시스템 상태 문구는 기재하지 말고 "
                "누락이 없으면 빈 배열 [].",
                '- nextQuery (string): 누락 항목을 보완할 추가 검색어. '
                '답변이 충분하면 빈 문자열 "".',
                "부가 설명이나 마크다운 코드블록 없이 아래 형식의 JSON 객체 하나만 출력하세요.",
                '{"answered": bool, "missing": [string], "nextQuery": string, '
                '"confidence": float}',
            ]
        )
        user_prompt = "\n\n".join(
            [f"질문: {question}", f"컨텍스트:\n{context_summary}", f"답변: {answer}"]
        )

        messages = [
            LlmMessage(role="system", content=system_prompt),
            LlmMessage(role="user", content=user_prompt),
        ]

        raw, cancelled = await collect_stream_with_cancel(
            self._llm_gateway.stream(
                GatewayCallCommand(messages, CRITIQUE_PROMPT_NAME, tenant or DEFAULT_TENANT)
            ),
            is_cancelled=is_cancelled,
            context="CritiqueGeneratorService",
        )
        if cancelled:
            return self._fallback_critique()

        return self._parse_critique(raw)

    @staticmethod
    def _build_context_summary(chunks: list[SimilaritySearchResult]) -> str:
        seen_parents: dict[str, SimilaritySearchResult] = {}
        for chunk in chunks:
            key = (
                chunk.metadata.parent_chunk_id
                or f"{chunk.metadata.document_id}:{chunk.metadata.chunk_index}"
            )
            if key not in seen_parents:
                seen_parents[key] = chunk

        deduped = list(seen_parents.values())[:MAX_CONTEXT_CHUNKS]

        blocks: list[str] = []
        total_chars = 0
        for index, chunk in enumerate(deduped):
            body = _truncate_text(chunk.metadata.parent_text or chunk.text, MAX_CHUNK_TEXT_CHARS)
            block = (
                f"[출처 {index + 1}: {chunk.metadata.file_name} "
                f"(섹션 {chunk.metadata.chunk_index + 1})]\n{body}"
            )
            separator_len = 2 if blocks else 0
            if total_chars + separator_len + len(block) > MAX_TOTAL_CONTEXT_CHARS:
                if not blocks:
                    blocks.append(_truncate_text(block, MAX_TOTAL_CONTEXT_CHARS))
                break
            blocks.append(block)
            total_chars += separator_len + len(block)

        return "\n\n".join(blocks)

    @staticmethod
    def _extract_json_dict(raw: str) -> dict[str, Any] | None:
        for match in _CODE_FENCE_PATTERN.finditer(raw):
            extracted = _scan_critique_json(match.group(1))
            if extracted is not None:
                return extracted
        return _scan_critique_json(raw)

    def _parse_critique(self, raw: str) -> Critique:
        parsed = self._extract_json_dict(raw)
        if parsed is None:
            logger.warning("Critique 응답에서 유효한 비평 JSON 객체를 찾지 못했습니다: %s", raw)
            return self._fallback_critique()

        answered = parsed.get("answered") is True

        missing_raw = parsed.get("missing")
        missing: list[str] = []
        if isinstance(missing_raw, list):
            seen_missing: set[str] = set()
            for item in missing_raw:
                if not isinstance(item, str):
                    continue
                cleaned = item.strip()
                if cleaned and cleaned not in seen_missing:
                    seen_missing.add(cleaned)
                    missing.append(cleaned)

        next_query_raw = parsed.get("nextQuery")
        next_query = next_query_raw.strip() if isinstance(next_query_raw, str) else ""

        confidence_raw = parsed.get("confidence")
        confidence = (
            float(confidence_raw)
            if isinstance(confidence_raw, int | float)
            and not isinstance(confidence_raw, bool)
            and math.isfinite(confidence_raw)
            and 0 <= confidence_raw <= 1
            else 0.0
        )

        return Critique.of(answered, missing, next_query, confidence)

    @staticmethod
    def _fallback_critique() -> Critique:
        return Critique.of(
            answered=False,
            missing=[],
            next_query="",
            confidence=0.0,
        )
