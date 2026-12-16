import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from redis.asyncio import Redis

from ai_service.observability.schemas import RagasEvalPayload
from ai_service.observability.service import RagasEvalService
from ai_service.rag.application.agentic_ask_use_case import AgenticAskUseCase
from ai_service.rag.application.ask_use_case import AskUseCase
from ai_service.rag.application.filter.rag_content_validator import RagContentValidator
from ai_service.rag.application.filter.secret_pii_scanner import SecretPiiScanner
from ai_service.rag.application.get_session_use_case import GetSessionUseCase
from ai_service.rag.application.get_sessions_use_case import GetSessionsUseCase
from ai_service.rag.application.query_complexity_router import QueryComplexityRouter
from ai_service.rag.infrastructure.messaging.ask_requested_consumer import (
    AskRequestedConsumer,
    AskRequestedMessage,
)
from ai_service.rag.rag_composition import RagComposition
from ai_service.rag.repository import ConversationSessionRepository
from ai_service.rag.schemas import GuardrailVerdict, IterationBudget


def _make_composition(
    ragas_eval_service: RagasEvalService | None = None,
) -> tuple[RagComposition, MagicMock]:
    ask_use_case_mock = MagicMock(spec=AskUseCase)
    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=None)
    session_repo_mock.persist = AsyncMock(return_value=None)
    session_repo_mock.update = AsyncMock(return_value=None)

    composition = RagComposition(
        ask_use_case=ask_use_case_mock,
        agentic_ask_use_case=MagicMock(spec=AgenticAskUseCase),
        query_complexity_router=router_mock,
        rag_validator=validator_mock,
        secret_pii_scanner=SecretPiiScanner(),
        get_session_use_case=MagicMock(spec=GetSessionUseCase),
        get_sessions_use_case=MagicMock(spec=GetSessionsUseCase),
        delete_session_use_case=MagicMock(),
        session_repo=session_repo_mock,
        budget=IterationBudget.of(3, 1000, 5000),
        confidence_threshold=0.8,
        hyde_max_query_words=5,
        guardrail_enabled=False,
        ragas_eval_service=ragas_eval_service,
    )
    return composition, ask_use_case_mock


@pytest.mark.asyncio
async def test_ask_requested_consumer_triggers_ragas_eval_on_success() -> None:
    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    composition, ask_mock = _make_composition(ragas_eval_service=ragas_mock)

    async def fake_ask_stream(command) -> AsyncIterator[str]:
        sources = [
            {"documentId": "doc-1", "snippet": "첫 번째 근거 본문", "score": 0.9},
            {"documentId": "doc-2", "snippet": "두 번째 근거 본문", "score": 0.8},
        ]
        yield f"__SOURCES:{json.dumps(sources)}"
        yield f"__CONFIDENCE:{json.dumps({'confidence': 0.9, 'missing': []})}"
        yield "답변입니다."

    ask_mock.execute.side_effect = fake_ask_stream

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    message = AskRequestedMessage(
        job_id="job-ragas-1",
        user_id="user-1",
        question="스펙 질문",
    )

    await consumer._process(message)

    ragas_mock.evaluate.assert_awaited_once()
    payload: RagasEvalPayload = ragas_mock.evaluate.await_args[0][0]
    assert payload.trace_id == "job-ragas-1"
    assert payload.question == "스펙 질문"
    assert payload.answer == "답변입니다."
    assert payload.contexts == ["첫 번째 근거 본문", "두 번째 근거 본문"]


@pytest.mark.asyncio
async def test_ask_requested_consumer_does_not_trigger_ragas_when_cancelled() -> None:
    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    composition, ask_mock = _make_composition(ragas_eval_service=ragas_mock)

    async def fake_ask_stream(command) -> AsyncIterator[str]:
        yield "취소 직전 토큰"

    ask_mock.execute.side_effect = fake_ask_stream

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    # 취소 감지되도록 설정
    redis_mock.get = AsyncMock(return_value="1")

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    message = AskRequestedMessage(
        job_id="job-ragas-cancelled",
        user_id="user-1",
        question="취소될 질문",
    )

    await consumer._process(message)

    ragas_mock.evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_ask_requested_consumer_isolates_ragas_eval_exception() -> None:
    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock(side_effect=RuntimeError("RAGAS 서비스 장애"))

    composition, ask_mock = _make_composition(ragas_eval_service=ragas_mock)

    async def fake_ask_stream(command) -> AsyncIterator[str]:
        yield "답변 내용입니다."

    ask_mock.execute.side_effect = fake_ask_stream

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    message = AskRequestedMessage(
        job_id="job-ragas-fail",
        user_id="user-1",
        question="장애 격리 테스트 질문",
    )

    # 예외가 밖으로 전파되지 않고 완료되어야 함
    await consumer._process(message)

    ragas_mock.evaluate.assert_awaited_once()
    # done 이벤트가 정상 발행되었는지 확인
    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1


@pytest.mark.asyncio
async def test_ask_requested_consumer_does_not_trigger_ragas_when_no_collected_tokens() -> None:
    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    composition, ask_mock = _make_composition(ragas_eval_service=ragas_mock)

    async def fake_ask_stream(command) -> AsyncIterator[str]:
        # 메타데이터 이벤트만 전달되고 실제 답변 토큰은 전혀 전달되지 않음
        yield f"__SOURCES:{json.dumps([])}"
        yield f"__CONFIDENCE:{json.dumps({'confidence': 0.5, 'missing': []})}"

    ask_mock.execute.side_effect = fake_ask_stream

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    message = AskRequestedMessage(
        job_id="job-ragas-empty-tokens",
        user_id="user-1",
        question="빈 답변 테스트",
    )

    await consumer._process(message)

    ragas_mock.evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_ask_requested_consumer_handles_none_ragas_service_gracefully() -> None:
    # ragas_eval_service가 주입되지 않은(None) 상태
    composition, ask_mock = _make_composition(ragas_eval_service=None)

    async def fake_ask_stream(command) -> AsyncIterator[str]:
        yield "정상적인 답변 토큰입니다."

    ask_mock.execute.side_effect = fake_ask_stream

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    message = AskRequestedMessage(
        job_id="job-ragas-service-none",
        user_id="user-1",
        question="서비스 None 테스트",
    )

    # 예외 없이 정상 종료되어야 함
    await consumer._process(message)

    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1


@pytest.mark.asyncio
async def test_ask_requested_consumer_triggers_ragas_empty_contexts_when_no_sources() -> None:
    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    composition, ask_mock = _make_composition(ragas_eval_service=ragas_mock)

    async def fake_ask_stream(command) -> AsyncIterator[str]:
        # sources 스트림 없이 답변만 생성된 경우
        yield "컨텍스트 없는 답변입니다."

    ask_mock.execute.side_effect = fake_ask_stream

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    message = AskRequestedMessage(
        job_id="job-ragas-no-sources",
        user_id="user-1",
        question="소스 없는 질문",
    )

    await consumer._process(message)

    ragas_mock.evaluate.assert_awaited_once()
    payload: RagasEvalPayload = ragas_mock.evaluate.await_args[0][0]
    assert payload.trace_id == "job-ragas-no-sources"
    assert payload.question == "소스 없는 질문"
    assert payload.answer == "컨텍스트 없는 답변입니다."
    assert payload.contexts == []


@pytest.mark.asyncio
async def test_ask_requested_consumer_publishes_done_before_eval_finishes() -> None:
    done_published = asyncio.Event()
    eval_started = asyncio.Event()
    finish_eval = asyncio.Event()

    redis_mock = MagicMock(spec=Redis)
    redis_mock.get = AsyncMock(return_value=None)

    async def fake_xadd(name: str, fields: dict[str, Any]) -> None:
        if fields.get("type") == "done":
            done_published.set()

    redis_mock.xadd = AsyncMock(side_effect=fake_xadd)

    async def blocking_evaluate(payload: RagasEvalPayload) -> None:
        eval_started.set()
        await finish_eval.wait()

    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock(side_effect=blocking_evaluate)

    composition, ask_mock = _make_composition(ragas_eval_service=ragas_mock)

    async def fake_ask_stream(command: Any) -> AsyncIterator[str]:
        yield "답변입니다."

    ask_mock.execute.side_effect = fake_ask_stream

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    message = AskRequestedMessage(
        job_id="job-ragas-order",
        user_id="user-1",
        question="평가 순서 테스트",
    )

    process_task = asyncio.create_task(consumer._process(message))

    try:
        # evaluate가 시작될 때까지 대기
        await asyncio.wait_for(eval_started.wait(), timeout=2.0)

        # evaluate가 아직 끝나지 않았지만 done 이벤트는 이미 발행되어 있어야 함
        assert (
            done_published.is_set()
        ), "evaluate가 끝나기 전에 done 이벤트가 이미 발행되어 있어야 합니다."
    finally:
        # 테스트 정리: evaluate를 진행시켜 process_task가 정상 종료되도록 함
        finish_eval.set()
        await process_task


@pytest.mark.asyncio
async def test_ask_requested_consumer_prefers_on_contexts_over_truncated_snippet() -> None:
    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    composition, ask_mock = _make_composition(ragas_eval_service=ragas_mock)
    full_parent_context = ("전체 부모 컨텍스트 본문 " * 30) + "300자 이후 핵심 사실"
    assert len(full_parent_context) > 300

    async def fake_ask_stream(command: Any) -> AsyncIterator[str]:
        assert command.on_contexts is not None
        res = command.on_contexts([full_parent_context])
        if asyncio.iscoroutine(res):
            await res
        sources = [
            {
                "documentId": "doc-1",
                "snippet": full_parent_context[:300] + "...",
                "score": 0.9,
            }
        ]
        yield f"__SOURCES:{json.dumps(sources)}"
        yield "300자 이후 핵심 사실에 기반한 답변입니다."

    ask_mock.execute.side_effect = fake_ask_stream

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    await consumer._process(
        AskRequestedMessage(job_id="job-full-ctx", user_id="user-1", question="핵심 사실은?")
    )

    ragas_mock.evaluate.assert_awaited_once()
    payload: RagasEvalPayload = ragas_mock.evaluate.await_args[0][0]
    assert payload.contexts == [full_parent_context]


@pytest.mark.asyncio
async def test_ask_requested_consumer_preserves_empty_eval_contexts_without_fallback() -> None:
    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    composition, ask_mock = _make_composition(ragas_eval_service=ragas_mock)

    async def fake_ask_stream(command: Any) -> AsyncIterator[str]:
        assert command.on_contexts is not None
        res = command.on_contexts([])
        if asyncio.iscoroutine(res):
            await res
        yield "검색 결과가 없습니다."

    ask_mock.execute.side_effect = fake_ask_stream

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    await consumer._process(
        AskRequestedMessage(job_id="job-empty-ctx", user_id="user-1", question="없는 질문")
    )

    ragas_mock.evaluate.assert_awaited_once()
    payload: RagasEvalPayload = ragas_mock.evaluate.await_args[0][0]
    assert payload.contexts == []


@pytest.mark.asyncio
async def test_ask_requested_consumer_collects_latest_on_contexts_in_agentic_path() -> None:
    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    composition, _ = _make_composition(ragas_eval_service=ragas_mock)
    composition.query_complexity_router.route.return_value = "complex"

    async def fake_agentic_stream(command: Any) -> AsyncIterator[str]:
        assert command.on_contexts is not None
        command.on_contexts(["1회차 원문 컨텍스트"])
        sources_1 = [{"documentId": "d1", "snippet": "1회차 스니펫", "score": 0.8}]
        yield f"__SOURCES:{json.dumps(sources_1)}"
        yield "1회차 답변"
        command.on_contexts(["2회차 고득점 원문 컨텍스트", "1회차 원문 컨텍스트"])
        sources_2 = [{"documentId": "d2", "snippet": "2회차 스니펫", "score": 0.95}]
        yield f"__SOURCES:{json.dumps(sources_2)}"
        yield " 보완 답변"

    composition.agentic_ask_use_case.execute.side_effect = fake_agentic_stream

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    await consumer._process(
        AskRequestedMessage(job_id="job-agentic-ctx", user_id="user-1", question="복합 비교 질문")
    )

    ragas_mock.evaluate.assert_awaited_once()
    payload: RagasEvalPayload = ragas_mock.evaluate.await_args[0][0]
    assert payload.contexts == ["2회차 고득점 원문 컨텍스트", "1회차 원문 컨텍스트"]


@pytest.mark.asyncio
async def test_ask_requested_consumer_real_ask_use_case_passes_masked_full_parent_text() -> None:
    from ai_service.core.config import Settings
    from ai_service.knowledge.schemas import SimilaritySearchResult, VectorDocumentMetadata
    from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
    from ai_service.prompt.schemas import PromptTemplate
    from ai_service.prompt.service import PromptService
    from ai_service.rag.application.conversational_query_rewriter_service import (
        ConversationalQueryRewriter,
    )
    from ai_service.rag.application.hybrid_search_use_case import (
        HybridSearchResult,
        HybridSearchUseCase,
    )

    parent_text = ("환불 규정 전문 내용입니다. " * 35) + "담당자 010-1234-5678 문의 바랍니다."
    assert len(parent_text) >= 500
    chunks = [
        SimilaritySearchResult(
            text="짧은 자식 스니펫 1",
            score=0.95,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="policy.pdf",
                chunk_index=0,
                parent_chunk_id="parent-1",
                parent_text=parent_text,
            ),
        ),
        SimilaritySearchResult(
            text="짧은 자식 스니펫 2",
            score=0.90,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="policy.pdf",
                chunk_index=1,
                parent_chunk_id="parent-1",
                parent_text=parent_text,
            ),
        ),
    ]

    llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_cmd: Any) -> AsyncIterator[str]:
        yield "환불은 7일 이내 가능합니다."

    llm_gateway.stream.side_effect = fake_stream

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(chunks=chunks, query_embedding=[0.1])

    prompt_service = AsyncMock(spec=PromptService)
    prompt_service.execute.return_value = PromptTemplate.create(
        "rag-qa-system", "Context: {{context}}\nDate: {{currentDate}}", ["context", "currentDate"]
    )

    llm_cache = AsyncMock()
    llm_cache.get.return_value = None
    semantic_cache = AsyncMock()
    semantic_cache.find_similar.return_value = None

    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=None)
    session_repo.persist = AsyncMock(return_value=None)
    session_repo.update = AsyncMock(return_value=None)

    query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    query_rewriter.is_follow_up.return_value = False

    real_ask_use_case = AskUseCase(
        llm_gateway=llm_gateway,
        hybrid_search=hybrid_search,
        get_active_prompt=prompt_service,
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        settings=Settings(semantic_cache_enabled=False),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo,
        query_rewriter=query_rewriter,
    )

    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    composition, _ = _make_composition(ragas_eval_service=ragas_mock)
    composition.ask_use_case = real_ask_use_case

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    await consumer._process(
        AskRequestedMessage(job_id="job-e2e-parent", user_id="user-1", question="환불 규정은?")
    )

    ragas_mock.evaluate.assert_awaited_once()
    payload: RagasEvalPayload = ragas_mock.evaluate.await_args[0][0]
    assert len(payload.contexts) == 1
    assert len(payload.contexts[0]) >= 500
    assert "010-1234-5678" not in payload.contexts[0]
    assert "[REDACTED_KR_PHONE]" in payload.contexts[0]

    # SSE sources 이벤트는 기존과 동일하게 발행됨
    sources_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "sources"
    ]
    assert len(sources_calls) == 1
