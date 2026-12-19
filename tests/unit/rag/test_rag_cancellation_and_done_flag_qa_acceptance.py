import json
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest
from redis.asyncio import Redis

from ai_service.core.config import Settings
from ai_service.knowledge.schemas import SimilaritySearchResult, VectorDocumentMetadata
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.observability.service import RagasEvalService
from ai_service.prompt.schemas import PromptTemplate
from ai_service.prompt.service import PromptService
from ai_service.rag.application.agentic_ask_use_case import AgenticAskUseCase
from ai_service.rag.application.ask_command import AskCommand
from ai_service.rag.application.ask_use_case import AskUseCase
from ai_service.rag.application.command.agentic_ask_command import (
    AgenticAskCommand,
    CancelCheckCallback,
)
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
from ai_service.rag.schemas import (
    ConversationSession,
    Critique,
    GuardrailVerdict,
    IterationBudget,
)


def _make_chunk(
    document_id: str = "doc-1",
    file_name: str = "policy.pdf",
    chunk_index: int = 0,
    text: str = "환불 정책은 구매 후 7일 이내 가능합니다.",
    score: float = 0.9,
) -> SimilaritySearchResult:
    return SimilaritySearchResult(
        text=text,
        score=score,
        metadata=VectorDocumentMetadata(
            document_id=document_id,
            file_name=file_name,
            chunk_index=chunk_index,
        ),
    )


def _make_prompt_service() -> AsyncMock:
    mock = AsyncMock(spec=PromptService)
    mock.execute.return_value = PromptTemplate.create(
        "rag-qa-system",
        "Context: {{context}}\nDate: {{currentDate}}",
        ["context", "currentDate"],
    )
    return mock


def _make_settings(*, semantic_cache_enabled: bool = True) -> Settings:
    return Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=semantic_cache_enabled,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )


def _make_composition(
    *,
    route: str,
    ask_use_case: AskUseCase | MagicMock | None = None,
    agentic_ask_use_case: AgenticAskUseCase | MagicMock | None = None,
    session_repo: MagicMock | None = None,
    budget: IterationBudget | None = None,
    ragas_eval_service: MagicMock | None = None,
) -> RagComposition:
    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = route

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    if session_repo is None:
        session_repo = MagicMock(spec=ConversationSessionRepository)
        session_repo.find_by_id = AsyncMock(return_value=None)
        session_repo.persist = AsyncMock(return_value=None)
        session_repo.update = AsyncMock(return_value=None)

    return RagComposition(
        ask_use_case=ask_use_case or MagicMock(spec=AskUseCase),
        agentic_ask_use_case=agentic_ask_use_case or MagicMock(spec=AgenticAskUseCase),
        query_complexity_router=router_mock,
        rag_validator=validator_mock,
        secret_pii_scanner=SecretPiiScanner(),
        get_session_use_case=MagicMock(spec=GetSessionUseCase),
        get_sessions_use_case=MagicMock(spec=GetSessionsUseCase),
        delete_session_use_case=MagicMock(),
        session_repo=session_repo,
        budget=budget or IterationBudget.of(3, 10000, 10000),
        confidence_threshold=0.8,
        hyde_max_query_words=5,
        guardrail_enabled=False,
        ragas_eval_service=ragas_eval_service,
    )


def test_command_backward_compatibility_with_optional_is_cancelled() -> None:
    """요구사항 1 검증: AskCommand·AgenticAskCommand 기존 위치·키워드 인자 호환 및 기본값 None."""
    cb: CancelCheckCallback = lambda: False  # noqa: E731

    ask_default = AskCommand(question="단순 질문")
    assert ask_default.is_cancelled is None

    ask_positional = AskCommand(
        "단순 질문",
        10,
        "tenant-a",
        True,
        "user-1",
        [{"role": "user", "content": "이전"}],
        "sess-1",
        None,
        None,
    )
    assert ask_positional.is_cancelled is None

    ask_with_cb = AskCommand(question="단순 질문", is_cancelled=cb)
    assert ask_with_cb.is_cancelled is cb

    budget = IterationBudget.of(3, 1000, 5000)
    agentic_default = AgenticAskCommand(question="복합 질문", budget=budget)
    assert agentic_default.is_cancelled is None

    agentic_with_cb = AgenticAskCommand(
        question="복합 질문",
        budget=budget,
        is_cancelled=cb,
    )
    assert agentic_with_cb.is_cancelled is cb


@pytest.mark.asyncio
async def test_ac1_ask_use_case_entry_cancel_skips_all_downstream_and_callbacks() -> None:
    """AC 1 보강: 진입 시점 취소면 모든 하위 의존성·캐시·콜백이 0회 호출되고 즉시 종료된다."""
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)
    mock_prompt_service = _make_prompt_service()
    mock_llm_cache = AsyncMock()
    mock_semantic_cache = AsyncMock()
    mock_session_repo = AsyncMock(spec=ConversationSessionRepository)
    mock_query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_critique = AsyncMock(spec=CritiqueGeneratorService)

    contexts_called = False
    progress_called = False

    def on_contexts(_ctx: list[str]) -> None:
        nonlocal contexts_called
        contexts_called = True

    def on_progress(_payload: dict[str, object]) -> None:
        nonlocal progress_called
        progress_called = True

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_prompt_service,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=_make_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique,
    )

    cmd = AskCommand(
        question="진입 취소 질문",
        session_id="sess-entry-cancel",
        on_contexts=on_contexts,
        on_progress=on_progress,
        is_cancelled=lambda: True,
    )
    results = [item async for item in use_case.execute(cmd)]

    assert results == []
    assert contexts_called is False
    assert progress_called is False
    mock_session_repo.find_by_id.assert_not_called()
    mock_query_rewriter.rewrite.assert_not_called()
    mock_hybrid_search.execute.assert_not_called()
    mock_prompt_service.execute.assert_not_called()
    mock_llm_cache.get.assert_not_called()
    mock_semantic_cache.find_similar.assert_not_called()
    mock_llm_gateway.stream.assert_not_called()
    mock_critique.generate.assert_not_called()


@pytest.mark.asyncio
async def test_ac2_ask_use_case_cancels_mid_filtered_stream_closes_raw_stream_and_skips_cache() -> (
    None
):
    """AC 2 보강: 개행 포함 다중 줄 토큰을 filter_token_stream으로 소비하는 도중 취소되어도
    raw_stream.aclose()가 호출되고 캐시 저장·비평 LLM이 실행되지 않는다.
    """
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[_make_chunk()], query_embedding=[0.1, 0.2]
    )

    cancelled = False
    raw_closed = False

    class MultiLineRawStream:
        def __init__(self) -> None:
            self._items = iter(["첫 번째 줄\n두 번째 줄\n세 번째 줄\n"])

        def __aiter__(self) -> "MultiLineRawStream":
            return self

        async def __anext__(self) -> str:
            try:
                return next(self._items)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

        async def aclose(self) -> None:
            nonlocal raw_closed
            raw_closed = True

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)
    mock_llm_gateway.stream.side_effect = lambda _cmd: MultiLineRawStream()

    mock_llm_cache = AsyncMock()
    mock_llm_cache.get.return_value = None
    mock_semantic_cache = AsyncMock()
    mock_semantic_cache.find_similar.return_value = None
    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_query_rewriter.is_follow_up.return_value = False

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=_make_settings(semantic_cache_enabled=True),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=AsyncMock(spec=ConversationSessionRepository),
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique,
    )

    emitted: list[str] = []
    cmd = AskCommand(question="다중 줄 스트림 취소", is_cancelled=lambda: cancelled)
    async for item in use_case.execute(cmd):
        emitted.append(item)
        if not item.startswith("__"):
            cancelled = True

    text_chunks = [item for item in emitted if not item.startswith("__")]
    assert text_chunks == ["첫 번째 줄\n"]
    assert raw_closed is True
    assert not any(item.startswith("__CONFIDENCE:") for item in emitted)
    mock_llm_cache.set_with_ttl.assert_not_called()
    mock_semantic_cache.store.assert_not_called()
    mock_critique.generate.assert_not_called()


@pytest.mark.asyncio
async def test_ac2_ask_use_case_cancels_right_after_stream_finishes_skips_cache_and_critique() -> (
    None
):
    """AC 2 경계: LLM 토큰 스트리밍이 정상 종료된 직후 캐시 저장·비평 호출 직전에 취소되면
    캐시에 저장하지 않고 비평 LLM도 호출하지 않는다.
    """
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[_make_chunk()], query_embedding=[0.1, 0.2]
    )

    cancelled = False

    async def single_token_stream(_cmd) -> AsyncIterator[str]:
        yield "마지막 토큰\n"

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)
    mock_llm_gateway.stream.side_effect = single_token_stream

    mock_llm_cache = AsyncMock()
    mock_llm_cache.get.return_value = None
    mock_semantic_cache = AsyncMock()
    mock_semantic_cache.find_similar.return_value = None
    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_query_rewriter.is_follow_up.return_value = False

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=_make_settings(semantic_cache_enabled=True),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=AsyncMock(spec=ConversationSessionRepository),
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique,
    )

    emitted: list[str] = []
    cmd = AskCommand(question="스트림 종료 직후 취소", is_cancelled=lambda: cancelled)
    async for item in use_case.execute(cmd):
        emitted.append(item)
        if item == "마지막 토큰\n":
            cancelled = True

    assert not any(item.startswith("__CONFIDENCE:") for item in emitted)
    mock_llm_cache.set_with_ttl.assert_not_called()
    mock_semantic_cache.store.assert_not_called()
    mock_critique.generate.assert_not_called()


@pytest.mark.asyncio
async def test_ac2_ask_use_case_raw_stream_without_aclose_cancels_safely() -> None:
    """AC 2 경계: raw_stream에 aclose 메서드가 없어도 취소 시 예외 없이 종료된다."""
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[_make_chunk()], query_embedding=[0.1, 0.2]
    )

    cancelled = False
    pulled = 0

    class NoAcloseStream:
        def __init__(self) -> None:
            self._tokens = iter(["토큰1 ", "토큰2 ", "토큰3"])

        def __aiter__(self) -> "NoAcloseStream":
            return self

        async def __anext__(self) -> str:
            nonlocal cancelled, pulled
            try:
                tok = next(self._tokens)
            except StopIteration as exc:
                raise StopAsyncIteration from exc
            pulled += 1
            if pulled == 2:
                cancelled = True
            return tok

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)
    mock_llm_gateway.stream.side_effect = lambda _cmd: NoAcloseStream()
    mock_llm_cache = AsyncMock()
    mock_llm_cache.get.return_value = None
    mock_semantic_cache = AsyncMock()
    mock_semantic_cache.find_similar.return_value = None
    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_query_rewriter.is_follow_up.return_value = False

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=_make_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=AsyncMock(spec=ConversationSessionRepository),
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique,
    )

    results = [
        item
        async for item in use_case.execute(
            AskCommand(question="aclose 없는 스트림 취소", is_cancelled=lambda: cancelled)
        )
    ]

    assert pulled == 2
    assert not any(r.startswith("__CONFIDENCE:") for r in results)
    mock_llm_cache.set_with_ttl.assert_not_called()
    mock_semantic_cache.store.assert_not_called()
    mock_critique.generate.assert_not_called()


@pytest.mark.asyncio
async def test_ac3_consumer_and_agentic_e2e_cancels_after_first_critique_without_second_turn() -> (
    None
):
    """AC 3 엔드투엔드: Consumer + 실제 AgenticAskUseCase에서 1회차 비평 직후 Redis 취소 시
    query_refiner·2회차 검색/LLM·refining 없이 종료되고 isCancelled: True 및 RAGAS 미실행 보장.
    """
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    cancel_flag = False

    async def fake_redis_get(key: str):
        if key == "job:job-agentic-after-critique:cancelled" and cancel_flag:
            return b"1"
        return None

    redis_mock.get = AsyncMock(side_effect=fake_redis_get)

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[_make_chunk()], query_embedding=[0.1, 0.2]
    )

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_cmd) -> AsyncIterator[str]:
        yield "1회차 답변입니다.\n"

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)

    async def fake_critique(*_args, **_kwargs) -> Critique:
        nonlocal cancel_flag
        cancel_flag = True
        return Critique.of(
            answered=False,
            missing=["추가 규정"],
            next_query="추가 규정 검색",
            confidence=0.4,
        )

    mock_critique.generate.side_effect = fake_critique
    mock_refiner = MagicMock(spec=QueryRefinerService)

    agentic_use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=mock_critique,
        query_refiner=mock_refiner,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    session = ConversationSession.create("user-1", "1회차 비평 후 취소")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=session)
    session_repo_mock.persist = AsyncMock(return_value=session)
    session_repo_mock.update = AsyncMock(return_value=session)

    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    composition = _make_composition(
        route="complex",
        agentic_ask_use_case=agentic_use_case,
        session_repo=session_repo_mock,
        ragas_eval_service=ragas_mock,
    )
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    await consumer._process(
        AskRequestedMessage(
            job_id="job-agentic-after-critique",
            user_id="user-1",
            question="1회차 비평 후 취소",
            session_id=session.get_session_id(),
        )
    )

    assert mock_hybrid_search.execute.await_count == 1
    assert mock_llm_gateway.stream.call_count == 1
    assert mock_critique.generate.await_count == 1
    mock_refiner.refine.assert_not_called()
    ragas_mock.evaluate.assert_not_called()

    progress_phases = [
        json.loads(call.args[1]["data"]).get("phase")
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "progress"
    ]
    assert "refining" not in progress_phases

    updated_session = session_repo_mock.update.await_args[0][0]
    assert updated_session.turns[1].content == "1회차 답변입니다.\n"
    assert updated_session.turns[1].is_cancelled is True

    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    done_data = json.loads(done_calls[0].args[1]["data"])
    assert done_data["isCancelled"] is True


@pytest.mark.asyncio
async def test_ac3_agentic_cancels_after_refining_before_second_iteration_searching() -> None:
    """AC 3 경계: 1회차 refining 이벤트 직후 취소가 전환되면
    2회차 searching과 검색이 실행되지 않는다.
    """
    cancelled = False
    events: list[dict[str, object]] = []

    async def on_progress(data: dict[str, object]) -> None:
        nonlocal cancelled
        events.append(data)
        if data.get("phase") == "refining":
            cancelled = True

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[_make_chunk()], query_embedding=[0.1, 0.2]
    )

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_cmd) -> AsyncIterator[str]:
        yield "1회차 답변\n"

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.return_value = Critique.of(
        answered=False, missing=["누락"], next_query="보완 쿼리", confidence=0.4
    )
    mock_refiner = MagicMock(spec=QueryRefinerService)
    mock_refiner.refine.return_value = "보완 쿼리"

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=mock_critique,
        query_refiner=mock_refiner,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    command = AgenticAskCommand(
        question="2회차 시작 직전 취소",
        budget=IterationBudget.of(max_iterations=3, token_budget=10000, timeout_ms=10000),
        confidence_threshold=0.8,
        on_progress=on_progress,
        is_cancelled=lambda: cancelled,
    )
    _ = [chunk async for chunk in use_case.execute(command)]

    assert mock_hybrid_search.execute.await_count == 1
    assert mock_llm_gateway.stream.call_count == 1
    assert not any(e.get("iteration") == 2 for e in events)


@pytest.mark.asyncio
async def test_ac3_agentic_cancels_during_critique_exception_skips_fallback_progress() -> None:
    """AC 3 실패 경로: 비평 호출 예외와 동시에 취소가 감지되면
    폴백 critiquing 진행 이벤트를 추가 발행하지 않는다.
    """
    cancelled = False
    events: list[dict[str, object]] = []

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[_make_chunk()], query_embedding=[0.1, 0.2]
    )
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_cmd) -> AsyncIterator[str]:
        yield "답변\n"

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)

    async def failing_critique(*_args, **_kwargs) -> Critique:
        nonlocal cancelled
        cancelled = True
        raise RuntimeError("critique llm failure")

    mock_critique.generate.side_effect = failing_critique

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=mock_critique,
        query_refiner=MagicMock(spec=QueryRefinerService),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    command = AgenticAskCommand(
        question="비평 예외 중 취소",
        budget=IterationBudget.of(max_iterations=2, token_budget=10000, timeout_ms=10000),
        on_progress=lambda data: events.append(data),
        is_cancelled=lambda: cancelled,
    )
    _ = [chunk async for chunk in use_case.execute(command)]

    critiquing_events = [e for e in events if e.get("phase") == "critiquing"]
    # 비평 호출 전 1회만 발행되고 예외 폴백용 2번째 critiquing 이벤트는 발행되지 않음
    assert len(critiquing_events) == 1


@pytest.mark.asyncio
async def test_ac4_agentic_cancels_when_budget_exhausted_simultaneously() -> None:
    """AC 4 극단 경계: 토큰 예산이 1번째 토큰에서 소진된 직후 취소 플래그도 켜져 있으면
    isBudgetExhausted: true __CONFIDENCE나 progress 이벤트를 발행하지 않는다.
    """
    cancelled = False
    events: list[dict[str, object]] = []

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[_make_chunk()], query_embedding=[0.1, 0.2]
    )

    async def fake_stream(_cmd) -> AsyncIterator[str]:
        nonlocal cancelled
        yield "예산 초과를 유발하는 충분히 긴 토큰\n"
        cancelled = True

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)
    mock_llm_gateway.stream.side_effect = fake_stream
    mock_critique = AsyncMock(spec=CritiqueGeneratorService)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=mock_critique,
        query_refiner=MagicMock(spec=QueryRefinerService),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    command = AgenticAskCommand(
        question="예산 소진과 동시 취소",
        budget=IterationBudget.of(max_iterations=2, token_budget=1, timeout_ms=10000),
        on_progress=lambda data: events.append(data),
        is_cancelled=lambda: cancelled,
    )

    emitted: list[str] = []
    async for chunk in use_case.execute(command):
        emitted.append(chunk)
        if not chunk.startswith("__"):
            cancelled = True

    assert not any(c.startswith("__CONFIDENCE:") for c in emitted)
    assert not any(e.get("isBudgetExhausted") for e in events)
    assert not any(e.get("phase") == "critiquing" for e in events)
    mock_critique.generate.assert_not_called()


@pytest.mark.asyncio
async def test_ac4_agentic_cancels_mid_filtered_stream_closes_raw_stream_and_skips_critique() -> (
    None
):
    """AC 4 보강: 다중 줄 원시 토큰의 filter_token_stream 소비 루프 도중 취소 시
    raw_stream.aclose()가 호출되고 예산 초과·비평 이벤트가 발행되지 않는다.
    """
    cancelled = False
    raw_closed = False
    events: list[dict[str, object]] = []

    class MultiLineRawStream:
        def __init__(self) -> None:
            self._items = iter(["첫 줄\n둘째 줄\n셋째 줄\n"])

        def __aiter__(self) -> "MultiLineRawStream":
            return self

        async def __anext__(self) -> str:
            try:
                return next(self._items)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

        async def aclose(self) -> None:
            nonlocal raw_closed
            raw_closed = True

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[_make_chunk()], query_embedding=[0.1, 0.2]
    )
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)
    mock_llm_gateway.stream.side_effect = lambda _cmd: MultiLineRawStream()
    mock_critique = AsyncMock(spec=CritiqueGeneratorService)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=mock_critique,
        query_refiner=MagicMock(spec=QueryRefinerService),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    command = AgenticAskCommand(
        question="에이전틱 필터 스트림 취소",
        budget=IterationBudget.of(max_iterations=2, token_budget=1000, timeout_ms=10000),
        on_progress=lambda data: events.append(data),
        is_cancelled=lambda: cancelled,
    )

    emitted: list[str] = []
    async for chunk in use_case.execute(command):
        emitted.append(chunk)
        if not chunk.startswith("__"):
            cancelled = True

    text_chunks = [c for c in emitted if not c.startswith("__")]
    assert text_chunks == ["첫 줄\n"]
    assert raw_closed is True
    assert not any(c.startswith("__CONFIDENCE:") for c in emitted)
    assert not any(e.get("isBudgetExhausted") for e in events)
    assert not any(e.get("phase") == "critiquing" for e in events)
    mock_critique.generate.assert_not_called()


@pytest.mark.asyncio
async def test_ac5_consumer_check_cancelled_caches_true_and_avoids_redundant_redis_get() -> None:
    """요구사항 5 & AC 5 보강: check_cancelled가 한 번 True를 반환하면 was_cancelled를 캐싱해
    이후 중복 호출 시 Redis를 다시 조회하지 않는다.
    """
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=b"1")

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_ask_execute(command: AskCommand) -> AsyncIterator[str]:
        assert command.is_cancelled is not None
        assert await command.is_cancelled() is True
        # 이미 True가 캐싱된 상태에서 반복 호출해도 Redis 중복 조회가 없어야 함
        assert await command.is_cancelled() is True
        assert await command.is_cancelled() is True
        if False:
            yield ""

    ask_use_case_mock.execute.side_effect = fake_ask_execute

    composition = _make_composition(route="simple", ask_use_case=ask_use_case_mock)
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    await consumer._process(
        AskRequestedMessage(
            job_id="job-cache-cancel-flag",
            user_id="user-1",
            question="중복 조회 방지 테스트",
        )
    )

    assert redis_mock.get.await_count == 1
    redis_mock.get.assert_awaited_once_with("job:job-cache-cancel-flag:cancelled")

    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    assert json.loads(done_calls[0].args[1]["data"]) == {"isCancelled": True}


@pytest.mark.asyncio
async def test_ac5_consumer_simple_cancel_after_rewrite_and_search_keeps_rewritten_query() -> None:
    """AC 5 경계: 후속 질문 재작성(__REWRITTEN_QUERY) 후 하이브리드 검색 직후 취소되면
    세션에 중단 문구·rewritten_query·is_cancelled=True가 저장되고
    done에 rewrittenQuery와 isCancelled가 함께 포함된다.
    """
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    cancel_flag = False

    async def fake_redis_get(key: str):
        if key == "job:job-rewrite-cancel:cancelled" and cancel_flag:
            return b"1"
        return None

    redis_mock.get = AsyncMock(side_effect=fake_redis_get)

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)

    async def fake_search(_cmd) -> HybridSearchResult:
        nonlocal cancel_flag
        cancel_flag = True
        return HybridSearchResult(chunks=[_make_chunk()], query_embedding=[0.1, 0.2])

    mock_hybrid_search.execute.side_effect = fake_search

    mock_query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_query_rewriter.is_follow_up.return_value = True
    mock_query_rewriter.rewrite.return_value = "프리미엄 요금제 환불 기한"

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    session = ConversationSession.create("user-1", "프리미엄 요금제 알려줘").append_turn(
        "프리미엄 요금제 알려줘", "월 29,000원입니다."
    )
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=session)
    session_repo_mock.persist = AsyncMock(return_value=session)
    session_repo_mock.update = AsyncMock(return_value=session)

    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    ask_use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=AsyncMock(get=AsyncMock(return_value=None)),
        semantic_cache=AsyncMock(find_similar=AsyncMock(return_value=None)),
        settings=_make_settings(semantic_cache_enabled=False),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo_mock,
        query_rewriter=mock_query_rewriter,
    )

    composition = _make_composition(
        route="simple",
        ask_use_case=ask_use_case,
        session_repo=session_repo_mock,
        ragas_eval_service=ragas_mock,
    )
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    await consumer._process(
        AskRequestedMessage(
            job_id="job-rewrite-cancel",
            user_id="user-1",
            question="환불 기한은?",
            session_id=session.get_session_id(),
        )
    )

    mock_llm_gateway.stream.assert_not_called()
    ragas_mock.evaluate.assert_not_called()

    updated_session = session_repo_mock.update.await_args[0][0]
    last_turn = updated_session.turns[-1]
    assert last_turn.content == "답변 생성이 중단되었습니다."
    assert last_turn.is_cancelled is True
    assert last_turn.rewritten_query == "프리미엄 요금제 환불 기한"

    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    assert json.loads(done_calls[0].args[1]["data"]) == {
        "rewrittenQuery": "프리미엄 요금제 환불 기한",
        "isCancelled": True,
    }


@pytest.mark.asyncio
async def test_ac6_consumer_and_real_ask_use_case_mid_stream_cancel_propagates_aclose() -> None:
    """AC 6 엔드투엔드: Consumer가 두 번째 청크 시점에 취소로 break + stream.aclose()를 수행하면
    실제 AskUseCase 내부 raw_stream.aclose()까지 전파되고 캐시·비평·RAGAS가 생략된다.
    """
    redis_mock = MagicMock(spec=Redis)
    cancelled = False

    async def fake_xadd(_key: str, fields: dict[str, str]) -> None:
        nonlocal cancelled
        if fields.get("type") == "token":
            cancelled = True

    redis_mock.xadd = AsyncMock(side_effect=fake_xadd)
    redis_mock.get = AsyncMock(side_effect=lambda _key: b"1" if cancelled else None)

    raw_closed = False

    class TrackingRawStream:
        def __init__(self) -> None:
            self._items = iter(["첫 줄\n", "둘째 줄\n", "셋째 줄\n"])

        def __aiter__(self) -> "TrackingRawStream":
            return self

        async def __anext__(self) -> str:
            try:
                return next(self._items)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

        async def aclose(self) -> None:
            nonlocal raw_closed
            raw_closed = True

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[_make_chunk()], query_embedding=[0.1, 0.2]
    )
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)
    mock_llm_gateway.stream.side_effect = lambda _cmd: TrackingRawStream()
    mock_llm_cache = AsyncMock()
    mock_llm_cache.get.return_value = None
    mock_semantic_cache = AsyncMock()
    mock_semantic_cache.find_similar.return_value = None
    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_query_rewriter.is_follow_up.return_value = False

    session = ConversationSession.create("user-1", "연쇄 정리 테스트")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=session)
    session_repo_mock.persist = AsyncMock(return_value=session)
    session_repo_mock.update = AsyncMock(return_value=session)

    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    ask_use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=_make_settings(semantic_cache_enabled=True),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo_mock,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique,
    )

    composition = _make_composition(
        route="simple",
        ask_use_case=ask_use_case,
        session_repo=session_repo_mock,
        ragas_eval_service=ragas_mock,
    )
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    await consumer._process(
        AskRequestedMessage(
            job_id="job-chain-aclose",
            user_id="user-1",
            question="연쇄 정리 테스트",
            session_id=session.get_session_id(),
        )
    )

    assert raw_closed is True
    mock_llm_cache.set_with_ttl.assert_not_called()
    mock_semantic_cache.store.assert_not_called()
    mock_critique.generate.assert_not_called()
    ragas_mock.evaluate.assert_not_called()

    updated_session = session_repo_mock.update.await_args[0][0]
    assert updated_session.turns[1].content == "첫 줄\n"
    assert updated_session.turns[1].is_cancelled is True

    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    assert json.loads(done_calls[0].args[1]["data"]) == {"isCancelled": True}


@pytest.mark.asyncio
async def test_ac6_consumer_agentic_mid_cancel_calls_aclose_and_emits_done() -> None:
    """AC 6 에이전틱 경로: 스트리밍 도중 두 번째 청크 취소 시 stream.aclose(), is_cancelled=True,
    done 이벤트 isCancelled: true 및 RAGAS 미실행 검증.
    """
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(side_effect=[None, b"1"])

    stream_closed = False

    class TrackingAgenticStream:
        def __init__(self) -> None:
            self._items = iter(["에이전틱 1 ", "에이전틱 2 ", "에이전틱 3"])

        def __aiter__(self) -> "TrackingAgenticStream":
            return self

        async def __anext__(self) -> str:
            try:
                return next(self._items)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

        async def aclose(self) -> None:
            nonlocal stream_closed
            stream_closed = True

    agentic_mock = MagicMock(spec=AgenticAskUseCase)
    agentic_mock.execute.side_effect = lambda _cmd: TrackingAgenticStream()

    session = ConversationSession.create("user-1", "에이전틱 스트림 취소")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=session)
    session_repo_mock.persist = AsyncMock(return_value=session)
    session_repo_mock.update = AsyncMock(return_value=session)

    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    composition = _make_composition(
        route="complex",
        agentic_ask_use_case=agentic_mock,
        session_repo=session_repo_mock,
        ragas_eval_service=ragas_mock,
    )
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    await consumer._process(
        AskRequestedMessage(
            job_id="job-agentic-stream-aclose",
            user_id="user-1",
            question="에이전틱 스트림 취소",
            session_id=session.get_session_id(),
        )
    )

    assert stream_closed is True
    passed_command = agentic_mock.execute.call_args[0][0]
    assert passed_command.is_cancelled is not None

    updated_session = session_repo_mock.update.await_args[0][0]
    assert updated_session.turns[1].content == "에이전틱 1 "
    assert updated_session.turns[1].is_cancelled is True

    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    assert json.loads(done_calls[0].args[1]["data"]) == {"isCancelled": True}
    ragas_mock.evaluate.assert_not_called()


@pytest.mark.asyncio
async def test_ac6_consumer_calls_stream_aclose_on_stream_exception() -> None:
    """요구사항 7 실패 경로: 스트림 순회 중 예외가 발생해도
    finally에서 stream.aclose()가 반드시 호출된다.
    """
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    stream_closed = False

    class FailingStream:
        def __init__(self) -> None:
            self._step = 0

        def __aiter__(self) -> "FailingStream":
            return self

        async def __anext__(self) -> str:
            self._step += 1
            if self._step == 1:
                return "첫 토큰"
            raise RuntimeError("upstream LLM stream broken")

        async def aclose(self) -> None:
            nonlocal stream_closed
            stream_closed = True

    ask_mock = MagicMock(spec=AskUseCase)
    ask_mock.execute.side_effect = lambda _cmd: FailingStream()

    composition = _make_composition(route="simple", ask_use_case=ask_mock)
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    with pytest.raises(RuntimeError, match="upstream LLM stream broken"):
        await consumer._process(
            AskRequestedMessage(
                job_id="job-stream-error",
                user_id="user-1",
                question="스트림 오류 테스트",
            )
        )

    assert stream_closed is True


@pytest.mark.asyncio
async def test_ac6_consumer_handles_stream_without_aclose_safely() -> None:
    """요구사항 7 경계: aclose 메서드가 없는 커스텀 AsyncIterator에서도
    취소 종료가 안전하게 완료된다.
    """
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(side_effect=[None, b"1"])

    class NoAcloseConsumerStream:
        def __init__(self) -> None:
            self._items = iter(["토큰 A ", "토큰 B "])

        def __aiter__(self) -> "NoAcloseConsumerStream":
            return self

        async def __anext__(self) -> str:
            try:
                return next(self._items)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    ask_mock = MagicMock(spec=AskUseCase)
    ask_mock.execute.side_effect = lambda _cmd: NoAcloseConsumerStream()

    composition = _make_composition(route="simple", ask_use_case=ask_mock)
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    await consumer._process(
        AskRequestedMessage(
            job_id="job-no-aclose-stream",
            user_id="user-1",
            question="aclose 없는 스트림",
        )
    )

    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    assert json.loads(done_calls[0].args[1]["data"]) == {"isCancelled": True}


@pytest.mark.asyncio
async def test_ac7_consumer_normal_done_omits_is_cancelled_simple_and_agentic() -> None:
    """AC 7 보강: (1) 메타데이터 없는 단순 정상 완료 시 done에 data/isCancelled 없음,
    (2) 에이전틱 정상 완료 시 기존 메타데이터 유지 및 isCancelled 키 미포함.
    """
    # 1. 단순 경로 (메타데이터 없음)
    redis_simple = MagicMock(spec=Redis)
    redis_simple.xadd = AsyncMock()
    redis_simple.get = AsyncMock(return_value=None)

    ask_mock = MagicMock(spec=AskUseCase)

    async def simple_no_meta(_cmd) -> AsyncIterator[str]:
        yield "메타 없는 정상 답변"

    ask_mock.execute.side_effect = simple_no_meta

    consumer_simple = AskRequestedConsumer(
        "localhost:9092",
        redis_simple,
        _make_composition(route="simple", ask_use_case=ask_mock),
    )
    await consumer_simple._process(
        AskRequestedMessage(job_id="job-simple-no-meta", user_id="user-1", question="단순 정상")
    )

    simple_done_calls = [
        call for call in redis_simple.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(simple_done_calls) == 1
    assert simple_done_calls[0].args[1] == {"type": "done"}

    # 2. 에이전틱 경로 정상 완료
    redis_agentic = MagicMock(spec=Redis)
    redis_agentic.xadd = AsyncMock()
    redis_agentic.get = AsyncMock(return_value=None)

    agentic_mock = MagicMock(spec=AgenticAskUseCase)

    async def agentic_normal(command: AgenticAskCommand) -> AsyncIterator[str]:
        assert command.on_progress is not None
        await command.on_progress(
            {
                "iteration": 1,
                "phase": "critiquing",
                "confidence": 0.92,
                "missing": [],
                "refinedQueries": [],
            }
        )
        yield "에이전틱 정상 답변"

    agentic_mock.execute.side_effect = agentic_normal

    consumer_agentic = AskRequestedConsumer(
        "localhost:9092",
        redis_agentic,
        _make_composition(route="complex", agentic_ask_use_case=agentic_mock),
    )
    await consumer_agentic._process(
        AskRequestedMessage(job_id="job-agentic-normal", user_id="user-1", question="복합 정상")
    )

    agentic_done_calls = [
        call for call in redis_agentic.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(agentic_done_calls) == 1
    agentic_done_data = json.loads(agentic_done_calls[0].args[1]["data"])
    assert "isCancelled" not in agentic_done_data
    assert agentic_done_data == {
        "confidence": 0.92,
        "missing": [],
        "isBudgetExhausted": False,
        "iterations": 1,
        "refinedQueries": [],
    }


@pytest.mark.asyncio
async def test_ac8_consumer_with_real_agentic_isolates_redis_error_and_completes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """AC 8 보강: 실제 AgenticAskUseCase + Consumer 연동에서 Redis get 예외 발생 시
    WARNING 로그만 기록하고 정상 완료되며 done에 isCancelled 키가 포함되지 않는다.
    """
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(side_effect=RuntimeError("redis connection reset"))

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[_make_chunk()], query_embedding=[0.1, 0.2]
    )
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_cmd) -> AsyncIterator[str]:
        yield "정상 완료 에이전틱 답변\n"

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.95
    )

    agentic_use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=mock_critique,
        query_refiner=MagicMock(spec=QueryRefinerService),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    session = ConversationSession.create("user-1", "Redis 장애 에이전틱 질문")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=session)
    session_repo_mock.persist = AsyncMock(return_value=session)
    session_repo_mock.update = AsyncMock(return_value=session)

    composition = _make_composition(
        route="complex",
        agentic_ask_use_case=agentic_use_case,
        session_repo=session_repo_mock,
    )
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    with caplog.at_level("WARNING"):
        await consumer._process(
            AskRequestedMessage(
                job_id="job-agentic-redis-error",
                user_id="user-1",
                question="Redis 장애 에이전틱 질문",
                session_id=session.get_session_id(),
            )
        )

    assert any(record.levelname == "WARNING" for record in caplog.records)
    updated_session = session_repo_mock.update.await_args[0][0]
    assert updated_session.turns[1].content == "정상 완료 에이전틱 답변\n"
    assert updated_session.turns[1].is_cancelled is False

    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    done_data = json.loads(done_calls[0].args[1]["data"])
    assert "isCancelled" not in done_data
    assert done_data["confidence"] == 0.95


@pytest.mark.asyncio
async def test_ac8_consumer_recovers_from_transient_redis_error_and_detects_later_cancel(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """AC 8 경계: 일시적 Redis get 예외는 False로 격리하고, 이어지는 조회에서 b'1'이 반환되면
    취소를 정상 감지해 중단·isCancelled: True로 마무리한다.
    """
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(
        side_effect=[RuntimeError("redis connection reset"), b"1"]
    )

    ask_mock = MagicMock(spec=AskUseCase)

    async def fake_stream(_cmd) -> AsyncIterator[str]:
        yield "첫 토큰 "
        yield "두번째 토큰 "
        yield "세번째 토큰 "

    ask_mock.execute.side_effect = fake_stream

    session = ConversationSession.create("user-1", "일시 장애 후 취소")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=session)
    session_repo_mock.persist = AsyncMock(return_value=session)
    session_repo_mock.update = AsyncMock(return_value=session)

    composition = _make_composition(
        route="simple",
        ask_use_case=ask_mock,
        session_repo=session_repo_mock,
    )
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    with caplog.at_level("WARNING"):
        await consumer._process(
            AskRequestedMessage(
                job_id="job-transient-error-then-cancel",
                user_id="user-1",
                question="일시 장애 후 취소",
                session_id=session.get_session_id(),
            )
        )

    assert any(record.levelname == "WARNING" for record in caplog.records)
    token_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "token"
    ]
    assert [c.args[1]["data"] for c in token_calls] == ["첫 토큰 "]

    updated_session = session_repo_mock.update.await_args[0][0]
    assert updated_session.turns[1].content == "첫 토큰 "
    assert updated_session.turns[1].is_cancelled is True

    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    assert json.loads(done_calls[0].args[1]["data"]) == {"isCancelled": True}
