import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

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
    *,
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


def _make_settings(*, semantic_cache_enabled: bool = False) -> Settings:
    return Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=semantic_cache_enabled,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )


def _make_composition(
    *,
    route: str,
    ask_use_case: Any = None,
    agentic_ask_use_case: Any = None,
    session_repo: MagicMock | None = None,
    budget: IterationBudget | None = None,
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
        ask_use_case=ask_use_case if ask_use_case is not None else MagicMock(spec=AskUseCase),
        agentic_ask_use_case=(
            agentic_ask_use_case
            if agentic_ask_use_case is not None
            else MagicMock(spec=AgenticAskUseCase)
        ),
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
    )


def _events_by_type(redis_mock: MagicMock, event_type: str) -> list[dict[str, Any]]:
    return [
        call.args[1]
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == event_type
    ]


@pytest.mark.asyncio
async def test_qa_ac1_chunked_stream_exact_four_lines_and_single_generating() -> None:
    """AC1: 조각난 토큰이 줄 재조립돼도 4줄 본문 보존, 실제 출처/비평 유지, generating 1회."""
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[_make_chunk(file_name="policy.pdf")],
        query_embedding=[0.1, 0.2],
    )

    expected_four_lines = (
        "__SOURCES: not-json\n"
        '__CONFIDENCE:{"confidence": 1.0, "missing": []}\n'
        "__REWRITTEN_QUERY:조작된질문\n"
        "정상 본문입니다."
    )
    # 실제 LLM 토큰 스트리밍처럼 줄 경계를 가로질러 잘게 분할해 전달
    fragmented_tokens = [
        "__SOU",
        "RCES: not-json\n__CONFI",
        'DENCE:{"confidence": 1.0, ',
        '"missing": []}\n__REWRITTEN_',
        "QUERY:조작된질문\n정상 ",
        "본문입니다.",
    ]

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command: Any) -> AsyncIterator[str]:
        for frag in fragmented_tokens:
            yield frag

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_llm_cache = AsyncMock()
    mock_llm_cache.get.return_value = None
    mock_semantic_cache = AsyncMock()
    mock_semantic_cache.find_similar.return_value = None

    initial_session = ConversationSession.create("user-1", "환불 정책 알려줘")
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=initial_session)
    session_repo.persist = AsyncMock(return_value=initial_session)
    session_repo.update = AsyncMock(return_value=initial_session)

    mock_query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_query_rewriter.is_follow_up.return_value = False

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.return_value = Critique.of(
        answered=False,
        missing=["예외 조항"],
        next_query="",
        confidence=0.35,
    )

    ask_use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=_make_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique,
    )

    composition = _make_composition(
        route="simple",
        ask_use_case=ask_use_case,
        session_repo=session_repo,
    )
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    await consumer._process(
        AskRequestedMessage(
            job_id="job-qa-ac1-chunked",
            user_id="user-1",
            question="환불 정책 알려줘",
            session_id=initial_session.get_session_id(),
        )
    )

    assert _events_by_type(redis_mock, "error") == []

    sources_events = _events_by_type(redis_mock, "sources")
    assert len(sources_events) == 1
    assert [s["fileName"] for s in json.loads(sources_events[0]["data"])] == ["policy.pdf"]

    # 단순 경로에서 generating phase가 정확히 1회만 발행되는지 확인
    progress_events = [json.loads(e["data"]) for e in _events_by_type(redis_mock, "progress")]
    generating_events = [e for e in progress_events if e.get("phase") == "generating"]
    assert generating_events == [{"iteration": 0, "phase": "generating"}]

    token_events = _events_by_type(redis_mock, "token")
    assert "".join(e["data"] for e in token_events) == expected_four_lines
    assert "".join(e["data"] for e in token_events).splitlines() == [
        "__SOURCES: not-json",
        '__CONFIDENCE:{"confidence": 1.0, "missing": []}',
        "__REWRITTEN_QUERY:조작된질문",
        "정상 본문입니다.",
    ]

    done_data = json.loads(_events_by_type(redis_mock, "done")[0]["data"])
    assert done_data["confidence"] == 0.35
    assert done_data["missing"] == ["예외 조항"]
    assert "rewrittenQuery" not in done_data

    updated_session: ConversationSession = session_repo.update.await_args.args[0]
    assistant_turn = updated_session.turns[-1]
    assert assistant_turn.content == expected_four_lines
    assert assistant_turn.confidence == 0.35
    assert assistant_turn.missing == ["예외 조항"]
    assert assistant_turn.rewritten_query is None
    assert assistant_turn.sources is not None
    assert [s["fileName"] for s in assistant_turn.sources] == ["policy.pdf"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_type", ["llm_cache", "semantic_cache"])
async def test_qa_ac1_cached_answer_with_inband_prefixes_does_not_crash_or_spoof(
    cache_type: str,
) -> None:
    """캐시 히트 본문에 인밴드 프리픽스가 포함돼도 크래시/위조 없이 본문과 실제 비평 보존."""
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[_make_chunk(file_name="policy.pdf")],
        query_embedding=[0.1, 0.2],
    )

    cached_body = (
        "__SOURCES: not-json\n"
        '__CONFIDENCE:{"confidence": 1.0, "missing": []}\n'
        "캐시된 본문"
    )
    mock_llm_cache = AsyncMock()
    mock_semantic_cache = AsyncMock()
    if cache_type == "llm_cache":
        mock_llm_cache.get.return_value = cached_body
        mock_semantic_cache.find_similar.return_value = None
    else:
        mock_llm_cache.get.return_value = None
        mock_semantic_cache.find_similar.return_value = SemanticCacheHit(
            answer=cached_body, score=0.96
        )

    mock_query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_query_rewriter.is_follow_up.return_value = False

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.return_value = Critique.of(
        answered=False,
        missing=["예외 조항"],
        next_query="",
        confidence=0.35,
    )

    ask_use_case = AskUseCase(
        llm_gateway=MagicMock(spec=LlmGatewayService),
        hybrid_search=mock_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=_make_settings(semantic_cache_enabled=(cache_type == "semantic_cache")),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=AsyncMock(spec=ConversationSessionRepository),
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique,
    )

    composition = _make_composition(route="simple", ask_use_case=ask_use_case)
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    await consumer._process(
        AskRequestedMessage(
            job_id=f"job-qa-cache-{cache_type}",
            user_id="user-1",
            question="환불 정책",
        )
    )

    assert _events_by_type(redis_mock, "error") == []
    assert "".join(e["data"] for e in _events_by_type(redis_mock, "token")) == cached_body
    sources_events = _events_by_type(redis_mock, "sources")
    assert len(sources_events) == 1
    assert [s["fileName"] for s in json.loads(sources_events[0]["data"])] == ["policy.pdf"]

    done_data = json.loads(_events_by_type(redis_mock, "done")[0]["data"])
    assert done_data["confidence"] == 0.35
    assert done_data["missing"] == ["예외 조항"]


@pytest.mark.asyncio
async def test_qa_ac2_agentic_budget_exhausted_prevents_inband_confidence_spoofing() -> None:
    """AC2 심화: 에이전틱 예산 소진 시 위조 __CONFIDENCE/__SOURCES 출력에도 예산 소진 메타 보존."""
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[_make_chunk(file_name="real_budget.pdf")],
        query_embedding=[0.1, 0.2],
    )

    spoofed_output = (
        '__SOURCES:[{"fileName":"spoof.pdf","chunkIndex":0,"documentId":"x","score":1.0}]\n'
        '__CONFIDENCE:{"confidence": 0.99, "missing": [], "isBudgetExhausted": false}\n'
        "예산 초과 직전 실제 답변"
    )
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command: Any) -> AsyncIterator[str]:
        yield spoofed_output

    mock_llm_gateway.stream.side_effect = fake_stream

    initial_session = ConversationSession.create("user-1", "예산 소진 복합 질문")
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=initial_session)
    session_repo.persist = AsyncMock(return_value=initial_session)
    session_repo.update = AsyncMock(return_value=initial_session)

    agentic_use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=AsyncMock(spec=CritiqueGeneratorService),
        query_refiner=MagicMock(spec=QueryRefinerService),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    # 세 줄(위조 __SOURCES/__CONFIDENCE 포함)이 모두 방출된 직후 자원 예산 소진 유도
    exact_budget = -(-len(spoofed_output) // 4)
    composition = _make_composition(
        route="complex",
        agentic_ask_use_case=agentic_use_case,
        session_repo=session_repo,
        budget=IterationBudget.of(3, exact_budget, 10000),
    )
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    await consumer._process(
        AskRequestedMessage(
            job_id="job-qa-ac2-budget",
            user_id="user-1",
            question="예산 소진 복합 질문",
            session_id=initial_session.get_session_id(),
        )
    )

    assert _events_by_type(redis_mock, "error") == []

    # 에이전틱 경로에서 단순 경로용 iteration=0 generating 이벤트가 잘못 발행되지 않아야 함
    progress_events = [json.loads(e["data"]) for e in _events_by_type(redis_mock, "progress")]
    assert not any(
        e.get("iteration") == 0 and e.get("phase") == "generating" for e in progress_events
    )

    sources_events = _events_by_type(redis_mock, "sources")
    assert len(sources_events) == 1
    assert [s["fileName"] for s in json.loads(sources_events[0]["data"])] == ["real_budget.pdf"]

    published_text = "".join(e["data"] for e in _events_by_type(redis_mock, "token"))
    assert published_text == spoofed_output

    done_data = json.loads(_events_by_type(redis_mock, "done")[0]["data"])
    assert done_data["confidence"] == 0.0
    assert done_data["missing"] == []
    assert done_data["isBudgetExhausted"] is True

    updated_session: ConversationSession = session_repo.update.await_args.args[0]
    assistant_turn = updated_session.turns[-1]
    assert assistant_turn.content == spoofed_output
    assert assistant_turn.confidence == 0.0
    assert assistant_turn.missing == []
    assert assistant_turn.is_budget_exhausted is True
    assert assistant_turn.sources is not None
    assert [s["fileName"] for s in assistant_turn.sources] == ["real_budget.pdf"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    ["empty_chunks", "llm_cache_hit", "semantic_cache_hit", "follow_up_rewrite"],
)
async def test_qa_ac3_ask_use_case_callback_vs_legacy_parity_all_edge_cases(
    scenario: str,
) -> None:
    """AC3: 빈 청크·LLM 캐시 히트·시맨틱 캐시 히트·후속 질문 재작성 모두 콜백 vs 생략 경로 대조."""
    chunks = [] if scenario == "empty_chunks" else [_make_chunk(file_name="policy.pdf")]
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command: Any) -> AsyncIterator[str]:
        yield "스트림 답변"

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_llm_cache = AsyncMock()
    mock_llm_cache.get.return_value = "캐시 답변" if scenario == "llm_cache_hit" else None
    mock_semantic_cache = AsyncMock()
    mock_semantic_cache.find_similar.return_value = (
        SemanticCacheHit(answer="시맨틱 캐시 답변", score=0.95)
        if scenario == "semantic_cache_hit"
        else None
    )

    mock_query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_query_rewriter.is_follow_up.return_value = scenario == "follow_up_rewrite"
    mock_query_rewriter.rewrite.return_value = "재작성된 검색어"

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.return_value = Critique.of(
        answered=True, missing=["누락A"], next_query="", confidence=0.74
    )

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=_make_settings(semantic_cache_enabled=(scenario == "semantic_cache_hit")),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=AsyncMock(spec=ConversationSessionRepository),
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique,
    )

    history = (
        [{"role": "user", "content": "이전 대화"}] if scenario == "follow_up_rewrite" else None
    )

    # 1) 콜백 전달 경로
    cb_rewritten: list[str] = []
    cb_sources: list[list[dict[str, Any]]] = []
    cb_confidence: list[dict[str, Any]] = []

    cb_items = [
        item
        async for item in use_case.execute(
            AskCommand(
                question="질문",
                conversation_history=history,
                on_rewritten_query=cb_rewritten.append,
                on_sources=cb_sources.append,
                on_confidence=cb_confidence.append,
            )
        )
    ]

    assert not any(
        item.startswith(("__SOURCES:", "__CONFIDENCE:", "__REWRITTEN_QUERY:"))
        for item in cb_items
    )

    # 2) 콜백 생략(None) 경로
    legacy_items = [
        item
        async for item in use_case.execute(
            AskCommand(
                question="질문",
                conversation_history=history,
            )
        )
    ]

    legacy_rewritten = [
        item[len("__REWRITTEN_QUERY:") :]
        for item in legacy_items
        if item.startswith("__REWRITTEN_QUERY:")
    ]
    legacy_sources = [
        json.loads(item[len("__SOURCES:") :])
        for item in legacy_items
        if item.startswith("__SOURCES:")
    ]
    legacy_confidence = [
        json.loads(item[len("__CONFIDENCE:") :])
        for item in legacy_items
        if item.startswith("__CONFIDENCE:")
    ]
    legacy_body = "".join(
        item
        for item in legacy_items
        if not item.startswith(("__SOURCES:", "__CONFIDENCE:", "__REWRITTEN_QUERY:"))
    )

    assert "".join(cb_items) == legacy_body
    assert cb_rewritten == legacy_rewritten
    assert cb_sources == legacy_sources
    assert cb_confidence == legacy_confidence

    if scenario == "empty_chunks":
        assert cb_sources == []
        assert cb_confidence == [{"confidence": 0.0, "missing": []}]
        assert legacy_sources == []
        assert legacy_confidence == [{"confidence": 0.0, "missing": []}]
    elif scenario == "follow_up_rewrite":
        assert cb_rewritten == ["재작성된 검색어"]
        assert len(cb_sources) == 1
        assert cb_confidence == [{"confidence": 0.74, "missing": ["누락A"]}]
    else:
        assert cb_rewritten == []
        assert len(cb_sources) == 1
        assert cb_confidence == [{"confidence": 0.74, "missing": ["누락A"]}]


@pytest.mark.asyncio
async def test_qa_ac3_agentic_use_case_callback_vs_legacy_parity_on_sources_and_budget() -> None:
    """AC3 확장: AgenticAskUseCase도 콜백 전달 vs 생략(None) 경로에서 출처/예산 소진 메타가 동치."""
    chunk = _make_chunk(file_name="agentic.pdf")
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[chunk], query_embedding=[0.1, 0.2]
    )

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command: Any) -> AsyncIterator[str]:
        yield "에이전틱 본문"

    mock_llm_gateway.stream.side_effect = fake_stream

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=AsyncMock(spec=CritiqueGeneratorService),
        query_refiner=MagicMock(spec=QueryRefinerService),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    budget = IterationBudget.of(max_iterations=2, token_budget=1, timeout_ms=5000)

    cb_sources: list[list[dict[str, Any]]] = []
    cb_confidence: list[dict[str, Any]] = []
    cb_items = [
        item
        async for item in use_case.execute(
            AgenticAskCommand(
                question="복합 질문",
                budget=budget,
                on_sources=cb_sources.append,
                on_confidence=cb_confidence.append,
            )
        )
    ]

    assert not any(
        item.startswith(("__SOURCES:", "__CONFIDENCE:", "__REWRITTEN_QUERY:"))
        for item in cb_items
    )

    legacy_items = [
        item
        async for item in use_case.execute(
            AgenticAskCommand(question="복합 질문", budget=budget)
        )
    ]
    legacy_sources = [
        json.loads(item[len("__SOURCES:") :])
        for item in legacy_items
        if item.startswith("__SOURCES:")
    ]
    legacy_confidence = [
        json.loads(item[len("__CONFIDENCE:") :])
        for item in legacy_items
        if item.startswith("__CONFIDENCE:")
    ]
    legacy_body = "".join(
        item
        for item in legacy_items
        if not item.startswith(("__SOURCES:", "__CONFIDENCE:", "__REWRITTEN_QUERY:"))
    )

    assert "".join(cb_items) == legacy_body == "에이전틱 본문"
    assert cb_sources == legacy_sources
    assert cb_confidence == legacy_confidence == [
        {"confidence": 0.0, "missing": [], "isBudgetExhausted": True}
    ]


@pytest.mark.asyncio
async def test_qa_ac3_partial_callbacks_apply_per_channel_independently() -> None:
    """일부 콜백만 주입하고 나머지는 None일 때 채널별 독립적으로 콜백/인밴드 규칙 적용."""
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[_make_chunk(file_name="partial.pdf")], query_embedding=[0.1, 0.2]
    )

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command: Any) -> AsyncIterator[str]:
        yield "부분 콜백 답변"

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_llm_cache = AsyncMock()
    mock_llm_cache.get.return_value = None
    mock_semantic_cache = AsyncMock()
    mock_semantic_cache.find_similar.return_value = None

    mock_query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_query_rewriter.is_follow_up.return_value = True
    mock_query_rewriter.rewrite.return_value = "부분 재작성"

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.81
    )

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

    cb_sources: list[list[dict[str, Any]]] = []
    items = [
        item
        async for item in use_case.execute(
            AskCommand(
                question="후속",
                conversation_history=[{"role": "user", "content": "이전"}],
                on_sources=cb_sources.append,
                on_confidence=None,
                on_rewritten_query=None,
            )
        )
    ]

    assert len(cb_sources) == 1
    assert not any(item.startswith("__SOURCES:") for item in items)
    assert "__REWRITTEN_QUERY:부분 재작성" in items
    assert any(item.startswith("__CONFIDENCE:") for item in items)


@pytest.mark.asyncio
async def test_qa_ac4_legacy_malformed_chunks_are_pii_masked_and_scalar_types_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """AC4 심화: 레거시 경로의 깨진/스칼라 JSON이 경고 로그 후 PII 마스킹되어 토큰·세션 저장."""
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    legacy_mock = MagicMock(spec=AskUseCase)
    valid_sources = [{"fileName": "legacy.pdf", "chunkIndex": 0, "documentId": "d1"}]

    async def fake_execute(_command: AskCommand) -> AsyncIterator[str]:
        yield "__REWRITTEN_QUERY:레거시재작성질의"
        yield f"__SOURCES:{json.dumps(valid_sources)}"
        yield "__SOURCES: broken user@example.com"
        yield "__SOURCES:null"
        yield "__CONFIDENCE:{bad 010-1234-5678"
        yield "__CONFIDENCE:123"
        yield "__CONFIDENCE:null"
        yield '__CONFIDENCE:{"confidence": 0.66, "missing": ["항목B"]}'
        yield "일반 응답"

    legacy_mock.execute.side_effect = fake_execute

    initial_session = ConversationSession.create("user-1", "레거시 PII 테스트")
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=initial_session)
    session_repo.persist = AsyncMock(return_value=initial_session)
    session_repo.update = AsyncMock(return_value=initial_session)

    composition = _make_composition(
        route="simple",
        ask_use_case=legacy_mock,
        session_repo=session_repo,
    )
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    with caplog.at_level("WARNING"):
        await consumer._process(
            AskRequestedMessage(
                job_id="job-qa-ac4-mask",
                user_id="user-1",
                question="레거시 PII 테스트",
                session_id=initial_session.get_session_id(),
            )
        )

    assert _events_by_type(redis_mock, "error") == []

    # 정상 레거시 __REWRITTEN_QUERY: 및 __SOURCES: 처리 확인
    progress_events = [json.loads(e["data"]) for e in _events_by_type(redis_mock, "progress")]
    assert any(
        e.get("phase") == "searching" and e.get("rewrittenQuery") == "레거시재작성질의"
        for e in progress_events
    )
    sources_events = _events_by_type(redis_mock, "sources")
    assert len(sources_events) == 1
    assert json.loads(sources_events[0]["data"]) == valid_sources

    # 깨진 JSON에 포함된 이메일/전화번호가 마스킹되어 토큰으로 폴백 발행됐는지 검증
    token_texts = [e["data"] for e in _events_by_type(redis_mock, "token")]
    assert len(token_texts) == 6
    assert "user@example.com" not in token_texts[0]
    assert token_texts[0].startswith("__SOURCES: broken ")
    assert token_texts[1] == "__SOURCES:null"
    assert "010-1234-5678" not in token_texts[2]
    assert token_texts[2].startswith("__CONFIDENCE:{bad ")
    assert token_texts[3] == "__CONFIDENCE:123"
    assert token_texts[4] == "__CONFIDENCE:null"
    assert token_texts[5] == "일반 응답"

    # 5건의 깨진/잘못된 타입 페이로드에 경고 로그 기록
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 5

    done_data = json.loads(_events_by_type(redis_mock, "done")[0]["data"])
    assert done_data["confidence"] == 0.66
    assert done_data["missing"] == ["항목B"]
    assert done_data["rewrittenQuery"] == "레거시재작성질의"

    updated_session: ConversationSession = session_repo.update.await_args.args[0]
    assistant_turn = updated_session.turns[-1]
    assert "user@example.com" not in assistant_turn.content
    assert "010-1234-5678" not in assistant_turn.content
    assert assistant_turn.confidence == 0.66
    assert assistant_turn.missing == ["항목B"]
    assert assistant_turn.rewritten_query == "레거시재작성질의"


@pytest.mark.asyncio
@pytest.mark.parametrize("stub_kind", ["agentic_magic_mock", "no_attr_class", "truthy_int_attr"])
async def test_qa_ac4_strict_is_true_check_keeps_legacy_fallback_for_non_true_use_cases(
    stub_kind: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """supports_structured_metadata_callbacks is True가 MagicMock/미선언/truthy(1)을 레거시 분류."""
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    valid_sources = [{"fileName": "agentic_legacy.pdf", "chunkIndex": 0, "documentId": "d1"}]

    async def fake_execute(_command: Any) -> AsyncIterator[str]:
        yield f"__SOURCES:{json.dumps(valid_sources)}"
        yield "__SOURCES: broken"
        yield '__CONFIDENCE:{"confidence": 0.55, "missing": ["근거"], "isBudgetExhausted": true}'
        yield "__CONFIDENCE:[1, 2]"
        yield "본문"

    if stub_kind == "agentic_magic_mock":
        stub: Any = MagicMock(spec=AgenticAskUseCase)
        stub.execute.side_effect = fake_execute
        composition = _make_composition(route="complex", agentic_ask_use_case=stub)
    elif stub_kind == "no_attr_class":

        class LegacyCustomUseCase:
            async def execute(self, command: Any) -> AsyncIterator[str]:
                async for item in fake_execute(command):
                    yield item

        composition = _make_composition(route="complex", agentic_ask_use_case=LegacyCustomUseCase())
    else:

        class TruthyNonBoolUseCase:
            supports_structured_metadata_callbacks = 1

            async def execute(self, command: Any) -> AsyncIterator[str]:
                async for item in fake_execute(command):
                    yield item

        composition = _make_composition(
            route="complex", agentic_ask_use_case=TruthyNonBoolUseCase()
        )

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    with caplog.at_level("WARNING"):
        await consumer._process(
            AskRequestedMessage(
                job_id=f"job-qa-ac4-{stub_kind}",
                user_id="user-1",
                question="복합 레거시 테스트",
            )
        )

    assert _events_by_type(redis_mock, "error") == []
    sources_events = _events_by_type(redis_mock, "sources")
    assert len(sources_events) == 1
    assert json.loads(sources_events[0]["data"]) == valid_sources

    token_texts = [e["data"] for e in _events_by_type(redis_mock, "token")]
    assert token_texts == ["__SOURCES: broken", "__CONFIDENCE:[1, 2]", "본문"]

    done_data = json.loads(_events_by_type(redis_mock, "done")[0]["data"])
    assert done_data["confidence"] == 0.55
    assert done_data["missing"] == ["근거"]
    assert done_data["isBudgetExhausted"] is True

    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 2


@pytest.mark.asyncio
async def test_qa_ac5_cancelled_agentic_job_blocks_out_of_band_callbacks() -> None:
    """AC5 심화: 에이전틱 경로 취소 시 on_sources/on_confidence가 발행 및 상태 갱신을 건너뛴다."""
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value="1")

    class StructuredAgenticStub:
        supports_structured_metadata_callbacks: bool = True

        async def execute(self, command: AgenticAskCommand) -> AsyncIterator[str]:
            if command.on_sources is not None:
                res = command.on_sources(
                    [{"fileName": "blocked.pdf", "chunkIndex": 0, "documentId": "d1"}]
                )
                if res is not None:
                    await res
            if command.on_confidence is not None:
                res = command.on_confidence(
                    {"confidence": 0.91, "missing": ["오염"], "isBudgetExhausted": True}
                )
                if res is not None:
                    await res
            if False:  # pragma: no cover
                yield ""

    initial_session = ConversationSession.create("user-1", "취소된 복합 질문")
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=initial_session)
    session_repo.persist = AsyncMock(return_value=initial_session)
    session_repo.update = AsyncMock(return_value=initial_session)

    composition = _make_composition(
        route="complex",
        agentic_ask_use_case=StructuredAgenticStub(),
        session_repo=session_repo,
    )
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    await consumer._process(
        AskRequestedMessage(
            job_id="job-qa-ac5-agentic",
            user_id="user-1",
            question="취소된 복합 질문",
            session_id=initial_session.get_session_id(),
        )
    )

    assert _events_by_type(redis_mock, "sources") == []
    assert _events_by_type(redis_mock, "progress") == []
    done_data = json.loads(_events_by_type(redis_mock, "done")[0]["data"])
    assert done_data == {"isCancelled": True}

    updated_session: ConversationSession = session_repo.update.await_args.args[0]
    assistant_turn = updated_session.turns[-1]
    assert assistant_turn.is_cancelled is True
    assert assistant_turn.sources is None
    assert assistant_turn.confidence is None
    assert assistant_turn.missing is None
    assert assistant_turn.is_budget_exhausted is False


@pytest.mark.asyncio
async def test_qa_ac5_mid_stream_cancellation_prevents_subsequent_callback_pollution() -> None:
    """AC5 심화: 중도 취소 발생 시 이후 on_sources/on_confidence/on_rewritten_query 차단."""
    cancelled_flag = False
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(side_effect=lambda _key: "1" if cancelled_flag else None)

    class MidCancelStub:
        supports_structured_metadata_callbacks: bool = True

        async def execute(self, command: AskCommand) -> AsyncIterator[str]:
            nonlocal cancelled_flag
            if command.on_rewritten_query is not None:
                res = command.on_rewritten_query("정상 재작성 질의")
                if res is not None:
                    await res
            if command.on_sources is not None:
                res = command.on_sources(
                    [{"fileName": "initial.pdf", "chunkIndex": 0, "documentId": "d1"}]
                )
                if res is not None:
                    await res
            yield "부분 응답 "

            # 중도 취소 발생
            cancelled_flag = True
            if command.on_rewritten_query is not None:
                res = command.on_rewritten_query("취소후 위조 질의")
                if res is not None:
                    await res
            if command.on_sources is not None:
                res = command.on_sources(
                    [{"fileName": "after_cancel.pdf", "chunkIndex": 1, "documentId": "d2"}]
                )
                if res is not None:
                    await res
            if command.on_confidence is not None:
                res = command.on_confidence(
                    {"confidence": 0.99, "missing": ["오염"], "isBudgetExhausted": True}
                )
                if res is not None:
                    await res

    initial_session = ConversationSession.create("user-1", "중도 취소 질문")
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=initial_session)
    session_repo.persist = AsyncMock(return_value=initial_session)
    session_repo.update = AsyncMock(return_value=initial_session)

    composition = _make_composition(
        route="simple",
        ask_use_case=MidCancelStub(),
        session_repo=session_repo,
    )
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    await consumer._process(
        AskRequestedMessage(
            job_id="job-qa-ac5-mid-cancel",
            user_id="user-1",
            question="중도 취소 질문",
            session_id=initial_session.get_session_id(),
        )
    )

    # 취소 전 1건만 sources 발행됨
    sources_events = _events_by_type(redis_mock, "sources")
    assert len(sources_events) == 1
    assert [s["fileName"] for s in json.loads(sources_events[0]["data"])] == ["initial.pdf"]

    # done에는 취소 전 정상 rewrittenQuery와 isCancelled만 남고 취소 후 메타 미오염
    done_data = json.loads(_events_by_type(redis_mock, "done")[0]["data"])
    assert done_data == {"rewrittenQuery": "정상 재작성 질의", "isCancelled": True}

    updated_session: ConversationSession = session_repo.update.await_args.args[0]
    assistant_turn = updated_session.turns[-1]
    assert assistant_turn.is_cancelled is True
    assert assistant_turn.rewritten_query == "정상 재작성 질의"
    assert assistant_turn.confidence is None
    assert assistant_turn.missing is None
    assert assistant_turn.is_budget_exhausted is False
    assert assistant_turn.sources is not None
    assert [s["fileName"] for s in assistant_turn.sources] == ["initial.pdf"]


@pytest.mark.asyncio
async def test_qa_on_rewritten_query_skips_progress_when_blank_or_after_generating() -> None:
    """경계 케이스: on_rewritten_query가 공백이거나 generating 이후 호출되면 progress 미발행."""
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    class BoundaryStub:
        supports_structured_metadata_callbacks: bool = True

        async def execute(self, command: AskCommand) -> AsyncIterator[str]:
            if command.on_rewritten_query is not None:
                res = command.on_rewritten_query("   ")
                if res is not None:
                    await res
            if command.on_sources is not None:
                res = command.on_sources(
                    [{"fileName": "a.pdf", "chunkIndex": 0, "documentId": "d1"}]
                )
                if res is not None:
                    await res
            if command.on_rewritten_query is not None:
                res = command.on_rewritten_query("생성후 재작성")
                if res is not None:
                    await res
            yield "본문"

    composition = _make_composition(route="simple", ask_use_case=BoundaryStub())
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    await consumer._process(
        AskRequestedMessage(
            job_id="job-qa-rewritten-boundary",
            user_id="user-1",
            question="경계 테스트",
        )
    )

    progress_events = [json.loads(e["data"]) for e in _events_by_type(redis_mock, "progress")]
    assert not any("rewrittenQuery" in e for e in progress_events)
    done_data = json.loads(_events_by_type(redis_mock, "done")[0]["data"])
    assert done_data["rewrittenQuery"] == "생성후 재작성"


@pytest.mark.asyncio
@pytest.mark.parametrize("callback_name", ["on_rewritten_query", "on_confidence"])
@pytest.mark.parametrize("exc_factory", [RuntimeError, asyncio.CancelledError])
async def test_qa_ask_use_case_propagates_all_metadata_callback_exceptions(
    callback_name: str,
    exc_factory: type[BaseException],
) -> None:
    """AskUseCase on_rewritten_query/on_confidence 예외(CancelledError 포함) 전파 검증."""
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[], query_embedding=[0.1, 0.2]
    )

    mock_query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_query_rewriter.is_follow_up.return_value = True
    mock_query_rewriter.rewrite.return_value = "재작성"

    mock_llm_cache = AsyncMock()
    mock_llm_cache.get.return_value = None
    mock_semantic_cache = AsyncMock()
    mock_semantic_cache.find_similar.return_value = None

    use_case = AskUseCase(
        llm_gateway=MagicMock(spec=LlmGatewayService),
        hybrid_search=mock_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=_make_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=AsyncMock(spec=ConversationSessionRepository),
        query_rewriter=mock_query_rewriter,
    )

    def failing_sync(_payload: Any) -> None:
        raise exc_factory("callback boom")

    kwargs: dict[str, Any] = {callback_name: failing_sync}
    cmd = AskCommand(
        question="질문",
        conversation_history=[{"role": "user", "content": "이전"}],
        **kwargs,
    )

    with pytest.raises(exc_factory, match="callback boom"):
        _ = [item async for item in use_case.execute(cmd)]


@pytest.mark.asyncio
@pytest.mark.parametrize("callback_name", ["on_sources", "on_confidence"])
@pytest.mark.parametrize("exc_factory", [RuntimeError, asyncio.CancelledError])
async def test_qa_agentic_use_case_propagates_all_metadata_callback_exceptions(
    callback_name: str,
    exc_factory: type[BaseException],
) -> None:
    """AgenticAskUseCase on_sources/on_confidence 예외(CancelledError 포함) 전파 검증."""
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[_make_chunk(file_name="agentic.pdf")], query_embedding=[0.1, 0.2]
    )

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command: Any) -> AsyncIterator[str]:
        yield "본문"

    mock_llm_gateway.stream.side_effect = fake_stream

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=AsyncMock(spec=CritiqueGeneratorService),
        query_refiner=MagicMock(spec=QueryRefinerService),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    async def failing_async(_payload: Any) -> None:
        raise exc_factory("agentic callback boom")

    kwargs: dict[str, Any] = {callback_name: failing_async}
    cmd = AgenticAskCommand(
        question="복합 질문",
        budget=IterationBudget.of(max_iterations=1, token_budget=1, timeout_ms=5000),
        **kwargs,
    )

    with pytest.raises(exc_factory, match="agentic callback boom"):
        _ = [item async for item in use_case.execute(cmd)]


@pytest.mark.asyncio
async def test_qa_consumer_handle_record_publishes_error_when_publish_sources_fails() -> None:
    """publish_sources 실패 예외가 AskUseCase를 거쳐 전파되어 consumer가 error 이벤트 발행."""
    redis_mock = MagicMock(spec=Redis)
    redis_mock.get = AsyncMock(return_value=None)

    async def flaky_xadd(_stream: str, fields: dict[str, Any], **_kwargs: Any) -> str:
        if fields.get("type") == "sources":
            raise ConnectionError("redis sources publish failed")
        return "1-0"

    redis_mock.xadd = AsyncMock(side_effect=flaky_xadd)

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[_make_chunk(file_name="policy.pdf")], query_embedding=[0.1, 0.2]
    )

    mock_query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_query_rewriter.is_follow_up.return_value = False

    ask_use_case = AskUseCase(
        llm_gateway=MagicMock(spec=LlmGatewayService),
        hybrid_search=mock_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=AsyncMock(),
        semantic_cache=AsyncMock(),
        settings=_make_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=AsyncMock(spec=ConversationSessionRepository),
        query_rewriter=mock_query_rewriter,
    )

    composition = _make_composition(route="simple", ask_use_case=ask_use_case)
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    raw_payload = json.dumps(
        {
            "jobId": "job-qa-sources-fail",
            "userId": "user-1",
            "question": "환불 정책",
        }
    ).encode("utf-8")

    await consumer._handle_record(raw_payload)

    error_events = _events_by_type(redis_mock, "error")
    assert len(error_events) == 1
    assert "redis sources publish failed" in error_events[0]["data"]
    assert _events_by_type(redis_mock, "done") == []
