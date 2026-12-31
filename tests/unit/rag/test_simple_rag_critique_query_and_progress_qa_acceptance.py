import json
from collections.abc import AsyncIterator
from unittest.mock import ANY, AsyncMock, MagicMock

import pytest
from redis.asyncio import Redis

from ai_service.core.config import Settings
from ai_service.knowledge.schemas import SimilaritySearchResult, VectorDocumentMetadata
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.prompt.schemas import PromptTemplate
from ai_service.prompt.service import PromptService
from ai_service.rag.application.agentic_ask_use_case import AgenticAskUseCase
from ai_service.rag.application.ask_command import AskCommand
from ai_service.rag.application.ask_use_case import AskUseCase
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
from ai_service.rag.infrastructure.cache.redis_semantic_cache_adapter import SemanticCacheHit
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
    document_id: str = "doc-safety-1",
    file_name: str = "industrial_safety.pdf",
    chunk_index: int = 0,
    text: str = "산업안전보건법 제3조 적용 범위 본문입니다.",
    score: float = 0.91,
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


def _make_settings(*, semantic_cache_enabled: bool = False) -> Settings:
    return Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=semantic_cache_enabled,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )


def _make_llm_gateway(tokens: list[str]) -> MagicMock:
    mock = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        for token in tokens:
            yield token

    mock.stream.side_effect = fake_stream
    return mock


def _make_composition(
    ask_use_case: AskUseCase | MagicMock,
    session_repo: MagicMock,
) -> RagComposition:
    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    return RagComposition(
        ask_use_case=ask_use_case,
        agentic_ask_use_case=MagicMock(spec=AgenticAskUseCase),
        query_complexity_router=router_mock,
        rag_validator=validator_mock,
        secret_pii_scanner=SecretPiiScanner(),
        get_session_use_case=MagicMock(spec=GetSessionUseCase),
        get_sessions_use_case=MagicMock(spec=GetSessionsUseCase),
        delete_session_use_case=MagicMock(),
        session_repo=session_repo,
        budget=IterationBudget.of(3, 1000, 5000),
        confidence_threshold=0.8,
        hyde_max_query_words=5,
        guardrail_enabled=False,
    )


def test_ask_command_positional_and_keyword_backward_compatibility() -> None:
    """요구사항 1 검증: AskCommand의 기존 위치·키워드 인자 호출 하위 호환성 유지."""
    cmd_positional = AskCommand(
        "질문",
        10,
        "tenant-a",
        True,
        "user-1",
        [{"role": "user", "content": "이전 질문"}],
        "sess-1",
    )
    assert cmd_positional.question == "질문"
    assert cmd_positional.top_k == 10
    assert cmd_positional.tenant == "tenant-a"
    assert cmd_positional.use_hyde is True
    assert cmd_positional.user_id == "user-1"
    assert cmd_positional.session_id == "sess-1"
    assert cmd_positional.on_progress is None

    cmd_minimal = AskCommand(question="단독 질문")
    assert cmd_minimal.on_progress is None


@pytest.mark.asyncio
async def test_ac1_session_loaded_follow_up_passes_rewritten_question_to_critique() -> None:
    """수용 기준 1 보강: conversation_history 없이 session_id로 이력을 조회하는 후속 질문에서도
    재작성된 search_question이 CritiqueGeneratorService.generate에 전달된다.
    """
    chunk = _make_chunk()
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[chunk], query_embedding=[0.1, 0.2]
    )

    existing_session = ConversationSession.create("user-1", "산업안전보건법 알려줘").append_turn(
        user_content="산업안전보건법 알려줘",
        assistant_content="근로자 안전보건 법률입니다.",
    )
    mock_session_repo = MagicMock(spec=ConversationSessionRepository)
    mock_session_repo.find_by_id = AsyncMock(return_value=existing_session)

    mock_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_rewriter.is_follow_up.return_value = True
    mock_rewriter.rewrite.return_value = "산업안전보건법 적용 대상"

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.94
    )

    use_case = AskUseCase(
        llm_gateway=_make_llm_gateway(["모든 사업장입니다."]),
        hybrid_search=mock_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=AsyncMock(get=AsyncMock(return_value=None), set_with_ttl=AsyncMock()),
        semantic_cache=AsyncMock(find_similar=AsyncMock(return_value=None), store=AsyncMock()),
        settings=_make_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=mock_session_repo,
        query_rewriter=mock_rewriter,
        critique_generator=mock_critique,
    )

    command = AskCommand(
        question="그 법률 적용 대상은?",
        session_id=existing_session.get_session_id(),
        conversation_history=None,
    )
    results = [chunk_out async for chunk_out in use_case.execute(command)]

    mock_session_repo.find_by_id.assert_awaited_once_with(existing_session.get_session_id())
    mock_critique.generate.assert_awaited_once_with(
        "산업안전보건법 적용 대상",
        "모든 사업장입니다.",
        [chunk],
        "default",
    )
    assert "__REWRITTEN_QUERY:산업안전보건법 적용 대상" in results
    assert json.loads(results[-1][len("__CONFIDENCE:") :]) == {"confidence": 0.94, "missing": []}


@pytest.mark.asyncio
async def test_ac2_ac3_consumer_cache_hit_follow_up_progress_order_and_rewritten_critique() -> None:
    """수용 기준 2 & 3 보강: L1 캐시 적중 후속 질문이 Consumer + 실제 AskUseCase로 처리될 때
    search_question 비평 전달과 searching -> searching(rewrittenQuery) -> generating -> critiquing
    순서 및 token < critiquing < done 순서를 보장한다.
    (SPEC-138에 따라 다중 턴 후속 질문은 L2 시맨틱 캐시를 우회하므로 L1 캐시 적중 경로로 검증한다.)
    """
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    chunk = _make_chunk()
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[chunk], query_embedding=[0.1, 0.2]
    )

    mock_llm_gateway = _make_llm_gateway(["호출되면 안 됨"])
    mock_llm_cache = AsyncMock(
        get=AsyncMock(return_value="L1 캐시 답변입니다."),
        set_with_ttl=AsyncMock(),
    )
    mock_semantic_cache = AsyncMock(
        find_similar=AsyncMock(return_value=None),
        store=AsyncMock(),
    )

    mock_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_rewriter.is_follow_up.return_value = True
    mock_rewriter.rewrite.return_value = "산업안전보건법 적용 대상"

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.93
    )

    initial_session = ConversationSession.create("user-1", "산업안전보건법이란?").append_turn(
        user_content="산업안전보건법이란?",
        assistant_content="근로자 안전보건 법률입니다.",
    )
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock()

    ask_use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=_make_settings(semantic_cache_enabled=False),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo_mock,
        query_rewriter=mock_rewriter,
        critique_generator=mock_critique,
    )

    consumer = AskRequestedConsumer(
        "localhost:9092",
        redis_mock,
        _make_composition(ask_use_case, session_repo_mock),
    )

    await consumer._process(
        AskRequestedMessage(
            job_id="job-cache-l1",
            user_id="user-1",
            session_id=initial_session.get_session_id(),
            question="그 법률 적용 대상은?",
        )
    )

    mock_llm_gateway.stream.assert_not_called()
    mock_critique.generate.assert_awaited_once_with(
        "산업안전보건법 적용 대상",
        "L1 캐시 답변입니다.",
        [chunk],
        "default",
        is_cancelled=ANY,
    )

    all_events = [call.args[1] for call in redis_mock.xadd.await_args_list]
    progress_payloads = [
        json.loads(event["data"]) for event in all_events if event.get("type") == "progress"
    ]
    assert progress_payloads == [
        {"iteration": 0, "phase": "searching"},
        {"iteration": 0, "phase": "searching", "rewrittenQuery": "산업안전보건법 적용 대상"},
        {"iteration": 0, "phase": "generating"},
        {"iteration": 0, "phase": "critiquing"},
    ]

    last_token_idx = max(i for i, e in enumerate(all_events) if e.get("type") == "token")
    critiquing_idx = next(
        i
        for i, e in enumerate(all_events)
        if e.get("type") == "progress" and json.loads(e["data"]).get("phase") == "critiquing"
    )
    done_idx = next(i for i, e in enumerate(all_events) if e.get("type") == "done")
    assert last_token_idx < critiquing_idx < done_idx

    done_data = json.loads(all_events[done_idx]["data"])
    assert done_data == {
        "confidence": 0.93,
        "missing": [],
        "rewrittenQuery": "산업안전보건법 적용 대상",
    }

    session_repo_mock.update.assert_awaited_once()
    updated_session = session_repo_mock.update.await_args.args[0]
    assert updated_session.turns[-1].rewritten_query == "산업안전보건법 적용 대상"
    assert updated_session.turns[-1].confidence == 0.93


@pytest.mark.asyncio
async def test_ac2_ac3_consumer_single_turn_l2_semantic_cache_hit_progress_order() -> None:
    """수용 기준 2 & 3 보강: 단일 턴 L2 시맨틱 캐시 적중 시 Consumer + 실제 AskUseCase가
    searching -> generating -> critiquing 순서와 token < critiquing < done 순서를 보장한다.
    """
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    chunk = _make_chunk()
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[chunk], query_embedding=[0.1, 0.2]
    )

    mock_llm_gateway = _make_llm_gateway(["호출되면 안 됨"])
    mock_llm_cache = AsyncMock(
        get=AsyncMock(return_value=None),
        set_with_ttl=AsyncMock(),
    )
    mock_semantic_cache = AsyncMock(
        find_similar=AsyncMock(
            return_value=SemanticCacheHit(answer="L2 시맨틱 캐시 답변입니다.", score=0.95)
        ),
        store=AsyncMock(),
    )

    mock_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_rewriter.is_follow_up.return_value = False

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.93
    )

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=None)
    session_repo_mock.persist = AsyncMock()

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
        query_rewriter=mock_rewriter,
        critique_generator=mock_critique,
    )

    consumer = AskRequestedConsumer(
        "localhost:9092",
        redis_mock,
        _make_composition(ask_use_case, session_repo_mock),
    )

    await consumer._process(
        AskRequestedMessage(
            job_id="job-cache-l2-single",
            user_id="user-1",
            question="산업안전보건법 적용 대상은?",
        )
    )

    mock_llm_gateway.stream.assert_not_called()
    mock_critique.generate.assert_awaited_once_with(
        "산업안전보건법 적용 대상은?",
        "L2 시맨틱 캐시 답변입니다.",
        [chunk],
        "default",
        is_cancelled=ANY,
    )

    all_events = [call.args[1] for call in redis_mock.xadd.await_args_list]
    progress_payloads = [
        json.loads(event["data"]) for event in all_events if event.get("type") == "progress"
    ]
    assert progress_payloads == [
        {"iteration": 0, "phase": "searching"},
        {"iteration": 0, "phase": "generating"},
        {"iteration": 0, "phase": "critiquing"},
    ]

    last_token_idx = max(i for i, e in enumerate(all_events) if e.get("type") == "token")
    critiquing_idx = next(
        i
        for i, e in enumerate(all_events)
        if e.get("type") == "progress" and json.loads(e["data"]).get("phase") == "critiquing"
    )
    done_idx = next(i for i, e in enumerate(all_events) if e.get("type") == "done")
    assert last_token_idx < critiquing_idx < done_idx

    done_data = json.loads(all_events[done_idx]["data"])
    assert done_data == {
        "confidence": 0.93,
        "missing": [],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_level", ["l1", "l2"])
async def test_ac4_cache_hit_skips_critiquing_progress_when_no_chunks(cache_level: str) -> None:
    """수용 기준 4 보강: L1/L2 캐시 적중이어도 검색 청크가 0건이면 critiquing 진행 이벤트를
    발행하지 않고 confidence=0.0, missing=[]만 반환한다.
    """
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[], query_embedding=[0.1, 0.2]
    )

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    progress_events: list[dict[str, object]] = []

    async def on_progress(payload: dict[str, object]) -> None:
        progress_events.append(payload)

    use_case = AskUseCase(
        llm_gateway=_make_llm_gateway(["미사용"]),
        hybrid_search=mock_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=AsyncMock(
            get=AsyncMock(return_value="L1 캐시 답변" if cache_level == "l1" else None),
            set_with_ttl=AsyncMock(),
        ),
        semantic_cache=AsyncMock(
            find_similar=AsyncMock(
                return_value=SemanticCacheHit(answer="L2 캐시 답변", score=0.95)
                if cache_level == "l2"
                else None
            ),
            store=AsyncMock(),
        ),
        settings=_make_settings(semantic_cache_enabled=(cache_level == "l2")),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=AsyncMock(
            spec=ConversationSessionRepository,
            find_by_id=AsyncMock(return_value=None),
        ),
        query_rewriter=AsyncMock(
            spec=ConversationalQueryRewriter,
            is_follow_up=MagicMock(return_value=False),
        ),
        critique_generator=mock_critique,
    )

    results = [
        chunk_out
        async for chunk_out in use_case.execute(
            AskCommand(question="청크 없는 캐시 질문", on_progress=on_progress)
        )
    ]

    assert progress_events == []
    mock_critique.generate.assert_not_called()
    confidence_chunks = [r for r in results if r.startswith("__CONFIDENCE:")]
    assert len(confidence_chunks) == 1
    assert json.loads(confidence_chunks[0][len("__CONFIDENCE:") :]) == {
        "confidence": 0.0,
        "missing": [],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["no_chunks", "no_critique_generator"])
async def test_ac4_consumer_omits_critiquing_progress_when_critique_not_executed(
    scenario: str,
) -> None:
    """수용 기준 4 보강: Consumer + 실제 AskUseCase 경로에서 청크 0건 또는
    critique_generator=None이면 critiquing 진행 이벤트 없이 confidence=0.0을 반환한다.
    """
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    chunks = [] if scenario == "no_chunks" else [_make_chunk()]
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    mock_critique = (
        None if scenario == "no_critique_generator" else AsyncMock(spec=CritiqueGeneratorService)
    )
    mock_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_rewriter.is_follow_up.return_value = False

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=None)
    session_repo_mock.persist = AsyncMock(return_value=None)
    session_repo_mock.update = AsyncMock(return_value=None)

    ask_use_case = AskUseCase(
        llm_gateway=_make_llm_gateway(["단순 답변입니다."]),
        hybrid_search=mock_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=AsyncMock(get=AsyncMock(return_value=None), set_with_ttl=AsyncMock()),
        semantic_cache=AsyncMock(find_similar=AsyncMock(return_value=None), store=AsyncMock()),
        settings=_make_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo_mock,
        query_rewriter=mock_rewriter,
        critique_generator=mock_critique,
    )

    consumer = AskRequestedConsumer(
        "localhost:9092",
        redis_mock,
        _make_composition(ask_use_case, session_repo_mock),
    )

    await consumer._process(
        AskRequestedMessage(
            job_id=f"job-ac4-{scenario}",
            user_id="user-1",
            question="일반 질문",
        )
    )

    all_events = [call.args[1] for call in redis_mock.xadd.await_args_list]
    progress_payloads = [
        json.loads(event["data"]) for event in all_events if event.get("type") == "progress"
    ]
    assert progress_payloads == [
        {"iteration": 0, "phase": "searching"},
        {"iteration": 0, "phase": "generating"},
    ]
    assert all(p.get("phase") != "critiquing" for p in progress_payloads)

    done_events = [event for event in all_events if event.get("type") == "done"]
    assert len(done_events) == 1
    assert json.loads(done_events[0]["data"]) == {"confidence": 0.0, "missing": []}


@pytest.mark.asyncio
async def test_ac5_consumer_isolates_redis_failure_during_critiquing_progress_and_finishes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """수용 기준 5 보강: Consumer의 on_simple_progress(Redis xadd)가 critiquing 발행 시
    예외를 던져도 AskUseCase._emit_progress가 이를 격리하여 비평 및 done 이벤트가 정상 완료된다.
    """
    redis_mock = MagicMock(spec=Redis)
    redis_mock.get = AsyncMock(return_value=None)

    recorded_events: list[dict[str, str]] = []

    async def flaky_xadd(_stream_key: str, fields: dict[str, str]) -> str:
        if fields.get("type") == "progress":
            payload = json.loads(fields["data"])
            if payload.get("phase") == "critiquing":
                raise ConnectionError("Redis temporary failure during critiquing progress")
        recorded_events.append(fields)
        return "1-0"

    redis_mock.xadd = AsyncMock(side_effect=flaky_xadd)

    chunk = _make_chunk()
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[chunk], query_embedding=[0.1, 0.2]
    )

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.88
    )

    mock_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_rewriter.is_follow_up.return_value = False

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=None)
    session_repo_mock.persist = AsyncMock(return_value=None)
    session_repo_mock.update = AsyncMock(return_value=None)

    ask_use_case = AskUseCase(
        llm_gateway=_make_llm_gateway(["정상 답변입니다."]),
        hybrid_search=mock_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=AsyncMock(get=AsyncMock(return_value=None), set_with_ttl=AsyncMock()),
        semantic_cache=AsyncMock(find_similar=AsyncMock(return_value=None), store=AsyncMock()),
        settings=_make_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo_mock,
        query_rewriter=mock_rewriter,
        critique_generator=mock_critique,
    )

    consumer = AskRequestedConsumer(
        "localhost:9092",
        redis_mock,
        _make_composition(ask_use_case, session_repo_mock),
    )

    with caplog.at_level("WARNING"):
        await consumer._process(
            AskRequestedMessage(
                job_id="job-ac5-flaky-redis",
                user_id="user-1",
                question="일반 질문",
            )
        )

    mock_critique.generate.assert_awaited_once()
    done_events = [e for e in recorded_events if e.get("type") == "done"]
    assert len(done_events) == 1
    assert json.loads(done_events[0]["data"]) == {"confidence": 0.88, "missing": []}
    assert any(record.levelname == "WARNING" for record in caplog.records)


@pytest.mark.asyncio
async def test_ac5_critique_generator_exception_still_emits_critiquing_and_falls_back() -> None:
    """경계 케이스: critique_generator.generate 자체가 예외를 던질 때 critiquing 이벤트는
    호출 직전에 1회 발행되고 confidence=0.0, missing=[] 안전 폴백이 방출된다.
    """
    chunk = _make_chunk()
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[chunk], query_embedding=[0.1, 0.2]
    )

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.side_effect = TimeoutError("critique timeout")

    progress_events: list[dict[str, object]] = []

    def sync_on_progress(payload: dict[str, object]) -> None:
        progress_events.append(payload)

    use_case = AskUseCase(
        llm_gateway=_make_llm_gateway(["답변 텍스트"]),
        hybrid_search=mock_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=AsyncMock(get=AsyncMock(return_value=None), set_with_ttl=AsyncMock()),
        semantic_cache=AsyncMock(find_similar=AsyncMock(return_value=None), store=AsyncMock()),
        settings=_make_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=AsyncMock(
            spec=ConversationSessionRepository,
            find_by_id=AsyncMock(return_value=None),
        ),
        query_rewriter=AsyncMock(
            spec=ConversationalQueryRewriter,
            is_follow_up=MagicMock(return_value=False),
        ),
        critique_generator=mock_critique,
    )

    results = [
        chunk_out
        async for chunk_out in use_case.execute(
            AskCommand(question="비평 타임아웃 질문", on_progress=sync_on_progress)
        )
    ]

    assert progress_events == [{"iteration": 0, "phase": "critiquing"}]
    assert json.loads(results[-1][len("__CONFIDENCE:") :]) == {"confidence": 0.0, "missing": []}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "late_chunk",
    ["__REWRITTEN_QUERY:출처 이후 지연 도착", "__REWRITTEN_QUERY:\t\n "],
)
async def test_ac6_consumer_skips_rewritten_query_progress_after_sources_or_whitespace_only(
    late_chunk: str,
) -> None:
    """수용 기준 6 보강: __SOURCES: 수신으로 generating 단계가 선언된 직후(토큰 전) 도착하거나
    탭·개행 포함 공백 문자열인 __REWRITTEN_QUERY:는 추가 searching 이벤트를 발행하지 않는다.
    """
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_stream(_command) -> AsyncIterator[str]:
        if late_chunk.strip() == "__REWRITTEN_QUERY:":
            yield late_chunk
        yield "__SOURCES:" + json.dumps(
            [
                {
                    "fileName": "guide.pdf",
                    "chunkIndex": 0,
                    "documentId": "doc-1",
                    "snippet": "요약",
                    "score": 0.9,
                }
            ]
        )
        if late_chunk.strip() != "__REWRITTEN_QUERY:":
            yield late_chunk
        yield "답변 본문입니다."

    ask_use_case_mock.execute.side_effect = fake_stream

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=None)
    session_repo_mock.persist = AsyncMock(return_value=None)
    session_repo_mock.update = AsyncMock(return_value=None)

    consumer = AskRequestedConsumer(
        "localhost:9092",
        redis_mock,
        _make_composition(ask_use_case_mock, session_repo_mock),
    )

    await consumer._process(
        AskRequestedMessage(
            job_id="job-ac6-sources-guard",
            user_id="user-1",
            question="단순 질문",
        )
    )

    progress_payloads = [
        json.loads(call.args[1]["data"])
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "progress"
    ]
    assert progress_payloads == [
        {"iteration": 0, "phase": "searching"},
        {"iteration": 0, "phase": "generating"},
    ]


@pytest.mark.asyncio
async def test_consumer_cancelled_during_simple_stream_does_not_emit_critiquing() -> None:
    """경계 케이스: 단순 RAG 토큰 스트리밍 중 작업 취소가 감지되면 비평 단계에 진입하지 않아
    critiquing 진행 이벤트 및 비평 LLM 호출이 발생하지 않는다.
    """
    redis_mock = MagicMock(spec=Redis)
    cancelled = False

    async def fake_xadd(_key: str, fields: dict[str, str]) -> None:
        nonlocal cancelled
        if fields.get("type") == "token":
            cancelled = True

    redis_mock.xadd = AsyncMock(side_effect=fake_xadd)
    # __SOURCES, 첫 토큰 정상 처리 후 두 번째 토큰에서 취소 감지
    redis_mock.get = AsyncMock(side_effect=lambda _key: b"1" if cancelled else None)

    chunk = _make_chunk()
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[chunk], query_embedding=[0.1, 0.2]
    )

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.9
    )
    mock_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_rewriter.is_follow_up.return_value = False

    session = ConversationSession.create("user-1", "단순 질문")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=session)
    session_repo_mock.update = AsyncMock()

    ask_use_case = AskUseCase(
        llm_gateway=_make_llm_gateway(["첫 번째 줄\n", "두 번째 줄\n"]),
        hybrid_search=mock_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=AsyncMock(get=AsyncMock(return_value=None), set_with_ttl=AsyncMock()),
        semantic_cache=AsyncMock(find_similar=AsyncMock(return_value=None), store=AsyncMock()),
        settings=_make_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo_mock,
        query_rewriter=mock_rewriter,
        critique_generator=mock_critique,
    )

    consumer = AskRequestedConsumer(
        "localhost:9092",
        redis_mock,
        _make_composition(ask_use_case, session_repo_mock),
    )

    await consumer._process(
        AskRequestedMessage(
            job_id="job-simple-cancel-before-critique",
            user_id="user-1",
            session_id=session.get_session_id(),
            question="단순 질문",
        )
    )

    mock_critique.generate.assert_not_called()
    progress_payloads = [
        json.loads(call.args[1]["data"])
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "progress"
    ]
    assert progress_payloads == [
        {"iteration": 0, "phase": "searching"},
        {"iteration": 0, "phase": "generating"},
    ]
