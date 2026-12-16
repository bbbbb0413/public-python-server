"""SPEC-134 QA 수용 기준 검증 테스트.

RAGAS 품질 평가 원문 근거 컨텍스트 일치화, LLM 게이트웨이 단일화 및
평가 방식(evalMode) 영속화의 수용 기준과 경계·실패 경로를 검증한다.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from redis.asyncio import Redis

from ai_service.core.config import Settings
from ai_service.knowledge.schemas import SimilaritySearchResult, VectorDocumentMetadata
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.schemas import GatewayCallCommand
from ai_service.observability.repository import RagasEvaluationRepository
from ai_service.observability.schemas import (
    EVAL_MODE_HEURISTIC,
    EVAL_MODE_LLM,
    EVAL_MODE_UNKNOWN,
    RagasEvalPayload,
    RagasEvaluationOut,
    RagasScores,
)
from ai_service.observability.service import (
    DEFAULT_TENANT,
    NEUTRAL_CONTEXT_PRECISION,
    RAGAS_EVAL_FEATURE,
    RagasEvalService,
)
from ai_service.prompt.schemas import PromptTemplate
from ai_service.prompt.service import PromptService
from ai_service.rag.application.agentic_ask_use_case import (
    MAX_EVAL_CONTEXT_CHARS,
    MAX_EVAL_CONTEXT_CHUNKS,
    AgenticAskUseCase,
)
from ai_service.rag.application.ask_command import AskCommand
from ai_service.rag.application.ask_use_case import AskUseCase
from ai_service.rag.application.command.agentic_ask_command import AgenticAskCommand
from ai_service.rag.application.conversational_query_rewriter_service import (
    ConversationalQueryRewriter,
)
from ai_service.rag.application.critique_generator_service import CritiqueGeneratorService
from ai_service.rag.application.filter.rag_content_validator import RagContentValidator
from ai_service.rag.application.filter.secret_pii_scanner import SecretPiiScanner
from ai_service.rag.application.get_session_use_case import GetSessionUseCase
from ai_service.rag.application.get_sessions_use_case import GetSessionsUseCase
from ai_service.rag.application.hybrid_search_use_case import (
    HybridSearchResult,
    HybridSearchUseCase,
)
from ai_service.rag.application.query_complexity_router import QueryComplexityRouter
from ai_service.rag.application.query_refiner_service import QueryRefinerService
from ai_service.rag.infrastructure.messaging.ask_requested_consumer import (
    AskRequestedConsumer,
    AskRequestedMessage,
)
from ai_service.rag.rag_composition import RagComposition
from ai_service.rag.repository import ConversationSessionRepository
from ai_service.rag.schemas import Critique, GuardrailVerdict, IterationBudget
from tests.unit.observability.fakes import FakeRagasEvaluationRepository


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "llm_provider": "ollama",
        "openai_api_key": None,
        "ragas_llm_eval_enabled": False,
        "semantic_cache_enabled": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def _make_gateway_mock(
    tokens: list[str] | None = None,
    exc: BaseException | None = None,
    fail_after_tokens: list[str] | None = None,
) -> MagicMock:
    gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_cmd: GatewayCallCommand) -> AsyncIterator[str]:
        for token in fail_after_tokens or []:
            yield token
        if exc is not None:
            raise exc
        for token in tokens or []:
            yield token

    gateway.stream.side_effect = fake_stream
    return gateway


def _make_chunk(
    *,
    document_id: str = "doc-1",
    file_name: str = "policy.pdf",
    chunk_index: int = 0,
    text: str = "짧은 자식 본문",
    score: float = 0.9,
    parent_chunk_id: str | None = None,
    parent_text: str | None = None,
) -> SimilaritySearchResult:
    return SimilaritySearchResult(
        text=text,
        score=score,
        metadata=VectorDocumentMetadata(
            document_id=document_id,
            file_name=file_name,
            chunk_index=chunk_index,
            parent_chunk_id=parent_chunk_id,
            parent_text=parent_text,
        ),
    )


def _make_prompt_service() -> AsyncMock:
    prompt_service = AsyncMock(spec=PromptService)
    prompt_service.execute.return_value = PromptTemplate.create(
        "rag-qa-system",
        "Context:\n{{context}}\nDate: {{currentDate}}",
        ["context", "currentDate"],
    )
    return prompt_service


def _make_session_repo() -> MagicMock:
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=None)
    session_repo.persist = AsyncMock(return_value=None)
    session_repo.update = AsyncMock(return_value=None)
    return session_repo


def _make_composition(
    *,
    ask_use_case: Any = None,
    agentic_ask_use_case: Any = None,
    complexity: str = "simple",
    ragas_eval_service: RagasEvalService | None = None,
) -> RagComposition:
    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = complexity

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    return RagComposition(
        ask_use_case=ask_use_case or MagicMock(spec=AskUseCase),
        agentic_ask_use_case=agentic_ask_use_case or MagicMock(spec=AgenticAskUseCase),
        query_complexity_router=router_mock,
        rag_validator=validator_mock,
        secret_pii_scanner=SecretPiiScanner(),
        get_session_use_case=MagicMock(spec=GetSessionUseCase),
        get_sessions_use_case=MagicMock(spec=GetSessionsUseCase),
        delete_session_use_case=MagicMock(),
        session_repo=_make_session_repo(),
        budget=IterationBudget.of(3, 30000, 20000),
        confidence_threshold=0.8,
        hyde_max_query_words=5,
        guardrail_enabled=False,
        ragas_eval_service=ragas_eval_service,
    )


# ---------------------------------------------------------------------------
# 수용 기준 1: Ollama + openai_api_key=None + ragas_llm_eval_enabled=True
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac1_gateway_llm_eval_bypasses_chat_openai_and_records_llm_mode() -> None:
    repo = FakeRagasEvaluationRepository()
    gateway = _make_gateway_mock(
        tokens=['{"faithfulness": 0.92, "answerRelevancy": 0.88, "contextPrecision": 0.81}']
    )
    settings = _settings(llm_provider="ollama", openai_api_key=None, ragas_llm_eval_enabled=True)

    with patch("langchain_openai.ChatOpenAI") as mock_chat_openai:
        service = RagasEvalService(repo, settings, llm_gateway=gateway)
        await service.evaluate(
            RagasEvalPayload(
                trace_id="ac1-trace",
                question="환불 기한은 며칠인가요?",
                answer="구매 후 7일 이내 환불 가능합니다.",
                contexts=["미개봉 상품은 구매 후 7일 이내에 전액 환불 가능합니다."],
            )
        )

    mock_chat_openai.assert_not_called()
    gateway.stream.assert_called_once()
    cmd: GatewayCallCommand = gateway.stream.call_args.args[0]
    assert cmd.feature == RAGAS_EVAL_FEATURE == "ragas-eval"
    assert cmd.tenant == DEFAULT_TENANT == "default"
    assert "환불 기한은 며칠인가요?" in cmd.messages[1].content
    assert "구매 후 7일 이내 환불 가능합니다." in cmd.messages[1].content
    assert "미개봉 상품은 구매 후 7일 이내에 전액 환불 가능합니다." in cmd.messages[1].content

    assert len(repo.saved) == 1
    saved = repo.saved[0]
    assert saved.faithfulness == 0.92
    assert saved.answer_relevancy == 0.88
    assert saved.context_precision == 0.81
    assert saved.eval_mode == EVAL_MODE_LLM


@pytest.mark.asyncio
async def test_ac1_boundary_disabled_flag_skips_gateway_and_records_heuristic() -> None:
    repo = FakeRagasEvaluationRepository()
    gateway = _make_gateway_mock(
        tokens=['{"faithfulness": 0.99, "answerRelevancy": 0.99, "contextPrecision": 0.99}']
    )
    settings = _settings(llm_provider="ollama", openai_api_key=None, ragas_llm_eval_enabled=False)

    service = RagasEvalService(repo, settings, llm_gateway=gateway)
    await service.evaluate(
        RagasEvalPayload(trace_id="ac1-disabled", question="q", answer="a", contexts=["c"])
    )

    gateway.stream.assert_not_called()
    assert len(repo.saved) == 1
    assert repo.saved[0].eval_mode == EVAL_MODE_HEURISTIC
    assert repo.saved[0].context_precision == NEUTRAL_CONTEXT_PRECISION


# ---------------------------------------------------------------------------
# 수용 기준 2: 마크다운 코드블록 + snake_case 키 파싱
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_response",
    [
        '```json\n{"faithfulness": 0.8, "answer_relevancy": 0.7, "context_precision": 0.6}\n```',
        '```JSON\n{"faithfulness": 0.8, "answer_relevancy": 0.7, "context_precision": 0.6}\n```',
        '```\n{"faithfulness": 0.8, "answerRelevancy": 0.7, "context_precision": 0.6}\n```',
        (
            '```json\n{"note": "metadata only"}\n```\n'
            '최종 점수:\n```json\n{"faithfulness": 0.8, "answer_relevancy": 0.7, '
            '"context_precision": 0.6}\n```'
        ),
    ],
)
async def test_ac2_parses_code_fences_and_snake_case_variants(raw_response: str) -> None:
    repo = FakeRagasEvaluationRepository()
    gateway = _make_gateway_mock(tokens=[raw_response])
    service = RagasEvalService(
        repo, _settings(ragas_llm_eval_enabled=True), llm_gateway=gateway
    )

    await service.evaluate(
        RagasEvalPayload(trace_id="ac2-trace", question="q", answer="a", contexts=["c"])
    )

    assert len(repo.saved) == 1
    saved = repo.saved[0]
    assert saved.faithfulness == 0.8
    assert saved.answer_relevancy == 0.7
    assert saved.context_precision == 0.6
    assert saved.eval_mode == EVAL_MODE_LLM


# ---------------------------------------------------------------------------
# 수용 기준 3: 비정상 응답 / 범위 이탈 / 누락 / 예외 시 경고 로그 + 휴리스틱 폴백
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_output",
    [
        "",
        "   \n  ",
        "비구조화 텍스트 응답",
        '{"answerRelevancy": 0.7, "contextPrecision": 0.6}',
        '{"faithfulness": 0.8, "contextPrecision": 0.6}',
        '{"faithfulness": 0.8, "answerRelevancy": 0.7}',
        '{"faithfulness": 0.8, "answerRelevancy": false, "contextPrecision": 0.6}',
        '{"faithfulness": 0.8, "answerRelevancy": 0.7, "contextPrecision": true}',
        '{"faithfulness": 0.8, "answerRelevancy": 1.01, "contextPrecision": 0.6}',
        '{"faithfulness": 0.8, "answerRelevancy": 0.7, "contextPrecision": -0.01}',
        '{"faithfulness": 0.8, "answerRelevancy": -Infinity, "contextPrecision": 0.6}',
    ],
)
async def test_ac3_invalid_llm_outputs_log_warning_and_fallback_to_heuristic(
    invalid_output: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = FakeRagasEvaluationRepository()
    gateway = _make_gateway_mock(tokens=[invalid_output])
    service = RagasEvalService(
        repo, _settings(ragas_llm_eval_enabled=True), llm_gateway=gateway
    )

    with caplog.at_level(logging.WARNING):
        await service.evaluate(
            RagasEvalPayload(
                trace_id="ac3-invalid",
                question="refund policy",
                answer="refund policy applies",
                contexts=["refund policy applies within 7 days"],
            )
        )

    assert len(repo.saved) == 1
    assert repo.saved[0].eval_mode == EVAL_MODE_HEURISTIC
    assert repo.saved[0].context_precision == NEUTRAL_CONTEXT_PRECISION
    assert any(rec.levelname == "WARNING" for rec in caplog.records)


@pytest.mark.asyncio
async def test_ac3_mid_stream_connection_error_falls_back_to_heuristic_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = FakeRagasEvaluationRepository()
    gateway = _make_gateway_mock(
        fail_after_tokens=['{"faithfulness": 0.9, '],
        exc=ConnectionError("mid-stream disconnect"),
    )
    service = RagasEvalService(
        repo, _settings(ragas_llm_eval_enabled=True), llm_gateway=gateway
    )

    with caplog.at_level(logging.WARNING):
        await service.evaluate(
            RagasEvalPayload(trace_id="ac3-mid-err", question="q", answer="a", contexts=["c"])
        )

    assert len(repo.saved) == 1
    assert repo.saved[0].eval_mode == EVAL_MODE_HEURISTIC
    assert any("mid-stream disconnect" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# 수용 기준 4: asyncio.CancelledError 재전파
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac4_mid_stream_cancelled_error_propagates_without_persisting() -> None:
    repo = FakeRagasEvaluationRepository()
    gateway = _make_gateway_mock(
        fail_after_tokens=['{"faithfulness": 0.8'],
        exc=asyncio.CancelledError(),
    )
    service = RagasEvalService(
        repo, _settings(ragas_llm_eval_enabled=True), llm_gateway=gateway
    )

    with pytest.raises(asyncio.CancelledError):
        await service.evaluate(
            RagasEvalPayload(trace_id="ac4-mid-cancel", question="q", answer="a", contexts=["c"])
        )

    assert repo.saved == []


@pytest.mark.asyncio
async def test_ac4_direct_llm_eval_cancelled_error_propagates_without_persisting() -> None:
    repo = FakeRagasEvaluationRepository()

    async def cancelled_eval(_prompt: str) -> RagasScores:
        raise asyncio.CancelledError()

    service = RagasEvalService(repo, _settings(), llm_eval=cancelled_eval)

    with pytest.raises(asyncio.CancelledError):
        await service.evaluate(
            RagasEvalPayload(trace_id="ac4-direct", question="q", answer="a", contexts=["c"])
        )

    assert repo.saved == []


# ---------------------------------------------------------------------------
# 수용 기준 5: AskUseCase / AgenticAskUseCase 500자 parent_text + PII 마스킹 +
#              중복 제거 + SSE sources/토큰 순서 유지
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac5_simple_ask_end_to_end_passes_masked_500_char_parent_and_keeps_sse_order() -> (
    None
):
    long_child_text = "자식 청크 본문 " * 45  # 300자 초과 -> SSE snippet 절단 확인용
    parent_text = ("환불 정책 원문 전문입니다. " * 35) + "담당자 010-1234-5678 연락 바랍니다."
    assert len(long_child_text) > 300
    assert len(parent_text) >= 500

    chunks = [
        _make_chunk(
            document_id="doc-1",
            chunk_index=0,
            text=long_child_text,
            score=0.95,
            parent_chunk_id="parent-shared",
            parent_text=parent_text,
        ),
        _make_chunk(
            document_id="doc-1",
            chunk_index=1,
            text="동일 부모의 두 번째 자식",
            score=0.90,
            parent_chunk_id="parent-shared",
            parent_text=parent_text,
        ),
    ]

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(chunks=chunks, query_embedding=[0.1])

    llm_gateway = _make_gateway_mock(
        tokens=["환불은 7일 이내 가능합니다.\n", "미개봉 상품에 한합니다."]
    )
    llm_cache = AsyncMock()
    llm_cache.get.return_value = None
    semantic_cache = AsyncMock()
    semantic_cache.find_similar.return_value = None
    query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    query_rewriter.is_follow_up.return_value = False

    real_ask = AskUseCase(
        llm_gateway=llm_gateway,
        hybrid_search=hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        settings=_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=_make_session_repo(),
        query_rewriter=query_rewriter,
    )

    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    composition = _make_composition(
        ask_use_case=real_ask, complexity="simple", ragas_eval_service=ragas_mock
    )

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    await consumer._process(
        AskRequestedMessage(job_id="ac5-simple", user_id="user-1", question="환불 규정은?")
    )

    # RAGAS payload: 중복 제거 + PII 마스킹 + 500자 원문 부모 컨텍스트
    ragas_mock.evaluate.assert_awaited_once()
    payload: RagasEvalPayload = ragas_mock.evaluate.await_args[0][0]
    assert len(payload.contexts) == 1
    assert len(payload.contexts[0]) >= 500
    assert "010-1234-5678" not in payload.contexts[0]
    assert "[REDACTED_KR_PHONE]" in payload.contexts[0]
    assert "연락 바랍니다." in payload.contexts[0]

    # SSE 이벤트 순서 및 sources 300자 스니펫 유지 확인
    event_types = [call.args[1]["type"] for call in redis_mock.xadd.await_args_list]
    assert event_types == ["progress", "sources", "progress", "token", "token", "done"]

    sources_event = next(
        call.args[1]
        for call in redis_mock.xadd.await_args_list
        if call.args[1]["type"] == "sources"
    )
    parsed_sources = json.loads(sources_event["data"])
    assert len(parsed_sources) == 2
    assert len(parsed_sources[0]["snippet"]) == 303  # 300 + "..."
    assert parsed_sources[0]["snippet"].endswith("...")


@pytest.mark.asyncio
async def test_ac5_agentic_ask_end_to_end_passes_masked_500_char_parent_and_keeps_sse_order() -> (
    None
):
    parent_1 = ("1회차 환불 규정 원문입니다. " * 35) + "문의 010-2222-3333 바랍니다."
    parent_2 = ("2회차 예외 규정 원문입니다. " * 35) + "내선 010-4444-5555 안내."
    assert len(parent_1) >= 500
    assert len(parent_2) >= 500

    iter1_chunks = [
        _make_chunk(
            document_id="doc-1",
            chunk_index=0,
            text="짧은 자식 1A",
            score=0.75,
            parent_chunk_id="parent-1",
            parent_text=parent_1,
        ),
        _make_chunk(
            document_id="doc-1",
            chunk_index=1,
            text="짧은 자식 1B (동일 부모)",
            score=0.70,
            parent_chunk_id="parent-1",
            parent_text=parent_1,
        ),
    ]
    iter2_chunks = [
        _make_chunk(
            document_id="doc-2",
            chunk_index=0,
            text="짧은 자식 2",
            score=0.95,
            parent_chunk_id="parent-2",
            parent_text=parent_2,
        ),
    ]

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=iter1_chunks, query_embedding=[0.1]),
        HybridSearchResult(chunks=iter2_chunks, query_embedding=[0.2]),
    ]

    call_idx = 0
    llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_cmd: GatewayCallCommand) -> AsyncIterator[str]:
        nonlocal call_idx
        call_idx += 1
        yield f"회차-{call_idx} 답변입니다."

    llm_gateway.stream.side_effect = fake_stream

    critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    critique_generator.generate.side_effect = [
        Critique.of(answered=False, missing=["예외 규정"], next_query="예외 규정", confidence=0.45),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.93),
    ]

    real_agentic = AgenticAskUseCase(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=critique_generator,
        query_refiner=QueryRefinerService(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    composition = _make_composition(
        agentic_ask_use_case=real_agentic, complexity="complex", ragas_eval_service=ragas_mock
    )

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    await consumer._process(
        AskRequestedMessage(
            job_id="ac5-agentic",
            user_id="user-1",
            question="환불 규정과 예외 규정을 비교해 줘",
        )
    )

    ragas_mock.evaluate.assert_awaited_once()
    payload: RagasEvalPayload = ragas_mock.evaluate.await_args[0][0]
    assert len(payload.contexts) == 2
    # score 내림차순: parent_2(0.95) 먼저, parent_1(0.75) 다음 + 동일 부모 중복 제거 + PII 마스킹
    assert len(payload.contexts[0]) >= 500
    assert len(payload.contexts[1]) >= 500
    assert "010-4444-5555" not in payload.contexts[0]
    assert "[REDACTED_KR_PHONE]" in payload.contexts[0]
    assert "2회차 예외 규정 원문입니다." in payload.contexts[0]
    assert "010-2222-3333" not in payload.contexts[1]
    assert "[REDACTED_KR_PHONE]" in payload.contexts[1]
    assert "1회차 환불 규정 원문입니다." in payload.contexts[1]

    # SSE 순서: 각 회차에서 sources가 token보다 먼저 발행되고 마지막에 done 발행
    events = [call.args[1]["type"] for call in redis_mock.xadd.await_args_list]
    assert events[-1] == "done"
    first_sources_idx = events.index("sources")
    first_token_idx = events.index("token")
    assert first_sources_idx < first_token_idx


@pytest.mark.asyncio
async def test_ac5_ask_use_case_boundaries_dedup_fallback_key_whitespace_and_exact_1600_chars() -> (
    None
):
    exact_1600 = "B" * MAX_EVAL_CONTEXT_CHARS
    over_1601 = "C" * (MAX_EVAL_CONTEXT_CHARS + 1)

    chunks = [
        # parent_chunk_id=None -> document_id:chunk_index 기준 중복 제거
        _make_chunk(document_id="doc-a", chunk_index=0, text="중복 키 첫 번째"),
        _make_chunk(document_id="doc-a", chunk_index=0, text="중복 키 두 번째 (제외 대상)"),
        # 공백만 있는 청크 -> 제외 대상
        _make_chunk(document_id="doc-blank", chunk_index=0, text="   \n\t  "),
        # 정확히 1600자 -> 절단 없음
        _make_chunk(document_id="doc-1600", chunk_index=0, text="x", parent_text=exact_1600),
        # 1601자 -> 1597자 + "..." = 1600자
        _make_chunk(document_id="doc-1601", chunk_index=0, text="x", parent_text=over_1601),
    ]

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(chunks=chunks, query_embedding=[0.1])

    query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    query_rewriter.is_follow_up.return_value = True
    query_rewriter.rewrite.return_value = "재작성된 후속 질문"

    llm_cache = AsyncMock()
    llm_cache.get.return_value = None
    semantic_cache = AsyncMock()
    semantic_cache.find_similar.return_value = None

    use_case = AskUseCase(
        llm_gateway=_make_gateway_mock(tokens=["답변 토큰"]),
        hybrid_search=hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        settings=_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=_make_session_repo(),
        query_rewriter=query_rewriter,
    )

    emitted: list[list[str]] = []
    cmd = AskCommand(
        question="그건?",
        conversation_history=[{"role": "user", "content": "이전 질문"}],
        on_contexts=lambda ctx: emitted.append(ctx),
    )
    stream_items = [item async for item in use_case.execute(cmd)]

    # 스트림 순서 불변: __REWRITTEN_QUERY -> __SOURCES -> 토큰 -> __CONFIDENCE
    assert stream_items[0] == "__REWRITTEN_QUERY:재작성된 후속 질문"
    assert stream_items[1].startswith("__SOURCES:")
    assert stream_items[2] == "답변 토큰"
    assert stream_items[3].startswith("__CONFIDENCE:")

    assert len(emitted) == 1
    contexts = emitted[0]
    assert len(contexts) == 3
    assert contexts[0] == "중복 키 첫 번째"
    assert contexts[1] == exact_1600
    assert not contexts[1].endswith("...")
    assert len(contexts[2]) == MAX_EVAL_CONTEXT_CHARS
    assert contexts[2] == ("C" * (MAX_EVAL_CONTEXT_CHARS - 3)) + "..."


@pytest.mark.asyncio
async def test_ac5_agentic_boundaries_max_chunks_truncation_and_no_reemit_when_unchanged() -> None:
    iter1_chunks = [
        _make_chunk(
            document_id=f"doc-{i}",
            chunk_index=0,
            text=f"자식 {i}",
            score=0.99 - i * 0.01,
            parent_chunk_id=f"p-{i}",
            parent_text=("X" * 1800) if i == 0 else f"부모 원문 {i}",
        )
        for i in range(MAX_EVAL_CONTEXT_CHUNKS + 3)
    ]
    # 2회차에는 더 낮은 점수의 기존 청크만 반환 -> sources_updated=False
    iter2_lower_score = [
        _make_chunk(
            document_id="doc-0",
            chunk_index=0,
            text="낮은 점수 재검색",
            score=0.10,
            parent_chunk_id="p-0",
            parent_text="낮은 점수 부모",
        )
    ]

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=iter1_chunks, query_embedding=[0.1]),
        HybridSearchResult(chunks=iter2_lower_score, query_embedding=[0.2]),
    ]
    critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    critique_generator.generate.side_effect = [
        Critique.of(answered=False, missing=["추가 정보"], next_query="추가 정보", confidence=0.5),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.9),
    ]

    llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_cmd: GatewayCallCommand) -> AsyncIterator[str]:
        yield "답변"

    llm_gateway.stream.side_effect = fake_stream

    use_case = AgenticAskUseCase(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=critique_generator,
        query_refiner=QueryRefinerService(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    emitted: list[list[str]] = []
    cmd = AgenticAskCommand(
        question="상한 및 미갱신 경계 테스트",
        budget=IterationBudget.of(max_iterations=2, token_budget=30000, timeout_ms=20000),
        on_contexts=lambda ctx: emitted.append(ctx),
    )
    _ = [item async for item in use_case.execute(cmd)]

    # 1회차에만 방출되고, 2회차에는 sources_updated=False이므로 재방출되지 않음
    assert len(emitted) == 1
    assert len(emitted[0]) == MAX_EVAL_CONTEXT_CHUNKS
    assert len(emitted[0][0]) == MAX_EVAL_CONTEXT_CHARS
    assert emitted[0][0].endswith("...")


@pytest.mark.asyncio
async def test_ac5_agentic_empty_first_iteration_updates_on_second_iteration_hit() -> None:
    iter2_chunk = _make_chunk(
        document_id="doc-late",
        chunk_index=0,
        text="자식",
        score=0.92,
        parent_chunk_id="p-late",
        parent_text="2회차에 처음 발견된 원문 부모 컨텍스트",
    )
    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=[], query_embedding=[0.1]),
        HybridSearchResult(chunks=[iter2_chunk], query_embedding=[0.2]),
    ]
    critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    critique_generator.generate.side_effect = [
        Critique.of(answered=False, missing=["근거"], next_query="보충 검색", confidence=0.2),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.91),
    ]

    llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_cmd: GatewayCallCommand) -> AsyncIterator[str]:
        yield "답변"

    llm_gateway.stream.side_effect = fake_stream

    use_case = AgenticAskUseCase(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=critique_generator,
        query_refiner=QueryRefinerService(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    emitted: list[list[str]] = []
    cmd = AgenticAskCommand(
        question="1회차 빈 검색 후 2회차 발견",
        budget=IterationBudget.of(max_iterations=2, token_budget=30000, timeout_ms=20000),
        on_contexts=lambda ctx: emitted.append(ctx),
    )
    _ = [item async for item in use_case.execute(cmd)]

    assert emitted == [[], ["2회차에 처음 발견된 원문 부모 컨텍스트"]]


# ---------------------------------------------------------------------------
# 수용 기준 6: 검색 결과 0건(chunks=[]) 실제 AskUseCase + Consumer 연동
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac6_empty_search_results_end_to_end_passes_empty_contexts() -> None:
    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(chunks=[], query_embedding=[0.1])

    llm_cache = AsyncMock()
    llm_cache.get.return_value = None
    semantic_cache = AsyncMock()
    semantic_cache.find_similar.return_value = None
    query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    query_rewriter.is_follow_up.return_value = False

    real_ask = AskUseCase(
        llm_gateway=_make_gateway_mock(tokens=["관련 문서를 찾을 수 없습니다."]),
        hybrid_search=hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        settings=_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=_make_session_repo(),
        query_rewriter=query_rewriter,
    )

    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    composition = _make_composition(
        ask_use_case=real_ask, complexity="simple", ragas_eval_service=ragas_mock
    )

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    await consumer._process(
        AskRequestedMessage(job_id="ac6-empty", user_id="user-1", question="없는 규정 질문")
    )

    ragas_mock.evaluate.assert_awaited_once()
    payload: RagasEvalPayload = ragas_mock.evaluate.await_args[0][0]
    assert payload.contexts == []
    assert payload.answer == "관련 문서를 찾을 수 없습니다."


@pytest.mark.asyncio
async def test_ac6_boundary_explicit_empty_on_contexts_does_not_fallback_to_sources() -> None:
    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    ask_mock = MagicMock(spec=AskUseCase)

    async def fake_stream(command: AskCommand) -> AsyncIterator[str]:
        assert command.on_contexts is not None
        command.on_contexts([])
        sources = [{"documentId": "d1", "snippet": "사용되면 안 되는 스니펫"}]
        yield f"__SOURCES:{json.dumps(sources)}"
        yield "답변입니다."

    ask_mock.execute.side_effect = fake_stream
    composition = _make_composition(ask_use_case=ask_mock, ragas_eval_service=ragas_mock)

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    await consumer._process(
        AskRequestedMessage(job_id="ac6-no-fallback", user_id="user-1", question="빈 컨텍스트")
    )

    payload: RagasEvalPayload = ragas_mock.evaluate.await_args[0][0]
    assert payload.contexts == []


# ---------------------------------------------------------------------------
# 수용 기준 7: on_contexts 미호출 레거시/목 스트림의 snippet 폴백
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("complexity", ["simple", "complex"])
async def test_ac7_legacy_stream_without_on_contexts_falls_back_to_source_snippets(
    complexity: str,
) -> None:
    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    stream_mock = MagicMock()

    async def legacy_stream(_command: Any) -> AsyncIterator[str]:
        sources = [
            {"documentId": "d1", "snippet": "레거시 스니펫 1", "score": 0.9},
            {"documentId": "d2", "snippet": "", "score": 0.8},
            {"documentId": "d3", "score": 0.7},
            {"documentId": "d4", "snippet": "레거시 스니펫 2", "score": 0.6},
        ]
        yield f"__SOURCES:{json.dumps(sources)}"
        yield "레거시 답변"

    stream_mock.execute.side_effect = legacy_stream

    composition = _make_composition(
        ask_use_case=stream_mock if complexity == "simple" else None,
        agentic_ask_use_case=stream_mock if complexity == "complex" else None,
        complexity=complexity,
        ragas_eval_service=ragas_mock,
    )

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    await consumer._process(
        AskRequestedMessage(job_id=f"ac7-{complexity}", user_id="user-1", question="레거시 질문")
    )

    ragas_mock.evaluate.assert_awaited_once()
    payload: RagasEvalPayload = ragas_mock.evaluate.await_args[0][0]
    assert payload.contexts == ["레거시 스니펫 1", "레거시 스니펫 2"]


# ---------------------------------------------------------------------------
# 수용 기준 8: MongoDB 레거시 문서(evalMode 누락/None) + 신규 문서("llm") 혼합 조회·직렬화
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac8_repository_and_dto_restore_and_serialize_mixed_legacy_and_llm_docs() -> None:
    repo = RagasEvaluationRepository.__new__(RagasEvaluationRepository)
    mock_collection = MagicMock()
    repo._collection = mock_collection

    mock_cursor = MagicMock()
    mock_collection.find.return_value = mock_cursor
    mock_cursor.sort.return_value = mock_cursor
    mock_cursor.limit.return_value = mock_cursor
    mock_cursor.to_list = AsyncMock(
        return_value=[
            {
                "traceId": "new-llm",
                "question": "신규 질문",
                "faithfulness": 0.92,
                "answerRelevancy": 0.88,
                "contextPrecision": 0.81,
                "sampledAt": datetime(2026, 1, 3, tzinfo=UTC),
                "answer": "신규 답변",
                "contexts": ["원문 컨텍스트"],
                "evalMode": "llm",
            },
            {
                "traceId": "legacy-missing",
                "question": "과거 질문 (키 누락)",
                "faithfulness": 0.6,
                "answerRelevancy": 0.7,
                "contextPrecision": 0.5,
                "sampledAt": datetime(2026, 1, 2, tzinfo=UTC),
                "answer": "과거 답변",
                "contexts": ["과거 스니펫"],
            },
            {
                "traceId": "legacy-null",
                "question": "과거 질문 (None)",
                "faithfulness": 0.5,
                "answerRelevancy": 0.5,
                "contextPrecision": 0.5,
                "sampledAt": datetime(2026, 1, 1, tzinfo=UTC),
                "answer": None,
                "contexts": None,
                "evalMode": None,
            },
        ]
    )

    evaluations = await repo.find_recent(10)
    assert len(evaluations) == 3

    serialized = [RagasEvaluationOut.from_domain(e).model_dump(by_alias=True) for e in evaluations]

    assert evaluations[0].eval_mode == EVAL_MODE_LLM
    assert serialized[0]["evalMode"] == "llm"

    assert evaluations[1].eval_mode == EVAL_MODE_UNKNOWN
    assert serialized[1]["evalMode"] == "unknown"

    assert evaluations[2].eval_mode == EVAL_MODE_UNKNOWN
    assert serialized[2]["evalMode"] == "unknown"
