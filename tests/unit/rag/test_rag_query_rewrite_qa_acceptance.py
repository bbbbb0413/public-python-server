import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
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
from ai_service.rag.application.conversational_query_rewriter_service import (
    ConversationalQueryRewriter,
)
from ai_service.rag.application.filter.rag_content_validator import RagContentValidator
from ai_service.rag.application.filter.secret_pii_scanner import SecretPiiScanner
from ai_service.rag.application.get_session_use_case import GetSessionUseCase
from ai_service.rag.application.get_sessions_use_case import GetSessionsUseCase
from ai_service.rag.application.hybrid_search_use_case import (
    HybridSearchResult,
    HybridSearchUseCase,
)
from ai_service.rag.application.query_complexity_router import QueryComplexityRouter
from ai_service.rag.infrastructure.messaging.ask_requested_consumer import (
    AskRequestedConsumer,
    AskRequestedMessage,
)
from ai_service.rag.rag_composition import RagComposition
from ai_service.rag.repository import ConversationSessionRepository
from ai_service.rag.schemas import (
    ConversationSession,
    IterationBudget,
    SessionTurnOut,
)


@pytest.fixture
def mock_hybrid_search() -> AsyncMock:
    mock = AsyncMock(spec=HybridSearchUseCase)
    chunk = SimilaritySearchResult(
        text="산업안전보건법 제3조 적용 범위 본문 내용입니다.",
        score=0.91,
        metadata=VectorDocumentMetadata(
            file_name="industrial_safety.pdf",
            chunk_index=0,
            document_id="doc-safety-01",
        ),
    )
    mock.execute.return_value = HybridSearchResult(chunks=[chunk], query_embedding=[0.1, 0.2])
    return mock


@pytest.fixture
def mock_llm_gateway() -> MagicMock:
    mock = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        yield "산업안전보건법의 적용 대상은 모든 사업 또는 사업장입니다."

    mock.stream.side_effect = fake_stream
    return mock


@pytest.fixture
def mock_get_active_prompt() -> AsyncMock:
    mock = AsyncMock(spec=PromptService)
    mock.execute.return_value = PromptTemplate.create(
        "rag-qa-system", "Context: {{context}}\nQuestion: {{question}}", ["context", "question"]
    )
    return mock


@pytest.mark.asyncio
async def test_ac1_follow_up_rewritten_query_flow_to_done_event_and_session(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
) -> None:
    """수용 기준 1 (단순 질의):
    Given 이전 대화 이력이 존재하는 세션에서 후속 질문을 전송했을 때
    When 백엔드가 대화 맥락을 반영하여 검색 질문을 '산업안전보건법 적용 대상'으로 재작성하면
    Then 스트리밍 완료 이벤트(done) 및 세션 상세 조회(turns) 응답에
         rewrittenQuery: '산업안전보건법 적용 대상'이 포함된다.
    """
    mock_rewriter = AsyncMock(spec=ConversationalQueryRewriter)

    mock_rewriter.is_follow_up.return_value = True
    mock_rewriter.rewrite.return_value = "산업안전보건법 적용 대상"

    settings = Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=False,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    initial_session = ConversationSession.create("user-1", "산업안전보건법이란?")
    initial_session = initial_session.append_turn(
        user_content="산업안전보건법이란?",
        assistant_content="산업안전보건법은 근로자의 안전과 보건을 유지·증진하기 위한 법률입니다.",
    )
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock()

    ask_use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=AsyncMock(get=AsyncMock(return_value=None), store=AsyncMock()),
        semantic_cache=AsyncMock(find_similar=AsyncMock(return_value=None), store=AsyncMock()),
        settings=settings,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo_mock,
        query_rewriter=mock_rewriter,
    )

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"


    composition = RagComposition(
        ask_use_case=ask_use_case,
        agentic_ask_use_case=MagicMock(spec=AgenticAskUseCase),
        query_complexity_router=router_mock,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        get_session_use_case=MagicMock(spec=GetSessionUseCase),
        get_sessions_use_case=MagicMock(spec=GetSessionsUseCase),
        delete_session_use_case=MagicMock(),
        session_repo=session_repo_mock,
        budget=IterationBudget.of(3, 1000, 5000),
        confidence_threshold=0.8,
        hyde_max_query_words=5,
        guardrail_enabled=False,
    )

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    message = AskRequestedMessage(
        job_id="job-ac1-simple",
        user_id="user-1",
        session_id="session-ac1",
        question="그 법률의 적용 대상은 누구인가요?",
    )
    await consumer._process(message)

    # 1. 스트리밍 토큰에 __REWRITTEN_QUERY 누출 없음 검증
    token_events = [c for c in redis_mock.xadd.await_args_list if c.args[1].get("type") == "token"]
    assert len(token_events) > 0
    assert not any("__REWRITTEN_QUERY" in c.args[1]["data"] for c in token_events)

    # 2. done 이벤트에 rewrittenQuery 포함 검증
    done_events = [c for c in redis_mock.xadd.await_args_list if c.args[1].get("type") == "done"]
    assert len(done_events) == 1
    done_payload = json.loads(done_events[0].args[1]["data"])
    assert done_payload.get("rewrittenQuery") == "산업안전보건법 적용 대상"

    # 3. 세션 저장소 영속화 검증
    assert session_repo_mock.update.called
    saved_session: ConversationSession = session_repo_mock.update.call_args[0][0]
    last_turn = saved_session.turns[-1]
    assert last_turn.role == "assistant"
    assert last_turn.rewritten_query == "산업안전보건법 적용 대상"

    # 4. 세션 상세 조회 응답 DTO 직렬화(camelCase) 검증
    turn_out = SessionTurnOut.from_domain(last_turn)
    dumped = turn_out.model_dump(by_alias=True)
    assert dumped["rewrittenQuery"] == "산업안전보건법 적용 대상"


@pytest.mark.asyncio
async def test_ac1_agentic_follow_up_rewritten_query_flow() -> None:
    """수용 기준 1 (에이전틱 질의):
    Given 이전 대화 이력이 존재하는 세션에서 복잡한 후속 질문을 전송했을 때
    When 에이전틱 1회차 searching 단계에서 nextQuery로 재작성 질문이 방출되면
    Then 완료 이벤트와 세션 영속화에 rewrittenQuery로 담기고, 2회차 refinedQueries와 분리된다.
    """
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    agentic_use_case_mock = MagicMock(spec=AgenticAskUseCase)

    async def fake_agentic_execute(command) -> AsyncIterator[str]:
        if command.on_progress:
            # 1회차 searching: 대화 맥락 재작성 검색어 방출
            await command.on_progress(
                {
                    "iteration": 1,
                    "phase": "searching",
                    "confidence": 0.0,
                    "missing": [],
                    "nextQuery": "산업안전보건법 적용 대상",
                }
            )
            # 1회차 refining: 2회차용 추가 정제 질의 방출
            await command.on_progress(
                {
                    "iteration": 1,
                    "phase": "refining",
                    "confidence": 0.5,
                    "missing": ["예외 사업장"],
                    "nextQuery": "산업안전보건법 적용 제외 업종",
                }
            )
            # 2회차 critiquing: 정제 질의 누적 완료
            await command.on_progress(
                {
                    "iteration": 2,
                    "phase": "critiquing",
                    "confidence": 0.95,
                    "missing": [],
                    "refinedQueries": ["산업안전보건법 적용 제외 업종"],
                }
            )
        yield "에이전틱 최종 답변입니다."

    agentic_use_case_mock.execute.side_effect = fake_agentic_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "complex"

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    initial_session = ConversationSession.create("user-1", "그 법률 적용 대상")
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock()

    composition = RagComposition(
        ask_use_case=MagicMock(spec=AskUseCase),
        agentic_ask_use_case=agentic_use_case_mock,
        query_complexity_router=router_mock,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        get_session_use_case=MagicMock(spec=GetSessionUseCase),
        get_sessions_use_case=MagicMock(spec=GetSessionsUseCase),
        delete_session_use_case=MagicMock(),
        session_repo=session_repo_mock,
        budget=IterationBudget.of(3, 1000, 5000),
        confidence_threshold=0.8,
        hyde_max_query_words=5,
        guardrail_enabled=False,
    )

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    message = AskRequestedMessage(
        job_id="job-ac1-agentic",
        user_id="user-1",
        session_id="session-ac1-agentic",
        question="그 법률의 적용 대상은 누구인가요?",
    )
    await consumer._process(message)

    # done 이벤트 검증
    done_events = [c for c in redis_mock.xadd.await_args_list if c.args[1].get("type") == "done"]
    assert len(done_events) == 1
    done_payload = json.loads(done_events[0].args[1]["data"])
    assert done_payload.get("rewrittenQuery") == "산업안전보건법 적용 대상"
    # refinedQueries에 1회차 rewrittenQuery가 혼입되지 않고 2회차 정제 질의만 포함되었는지 확인
    assert done_payload.get("refinedQueries") == ["산업안전보건법 적용 제외 업종"]

    # 세션 턴 검증
    saved_session: ConversationSession = session_repo_mock.update.call_args[0][0]
    assistant_turn = saved_session.turns[-1]
    assert assistant_turn.rewritten_query == "산업안전보건법 적용 대상"
    assert assistant_turn.refined_queries == ["산업안전보건법 적용 제외 업종"]


@pytest.mark.asyncio
async def test_ac3_boundary_unrewritten_standalone_query_omits_rewritten_query(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
) -> None:
    """수용 기준 3 (경계 케이스):
    Given 이전 대화가 없거나 후속 질문이 아니어서 질문 재작성이 일어나지 않은 첫 단발성 질의인 경우
    When 답변이 생성 완료되면
    Then rewrittenQuery는 None/undefined로 처리되고 done 이벤트 및 세션에 누출/표시되지 않는다.
    """
    mock_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_rewriter.is_follow_up.return_value = False

    settings = Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=False,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )

    ask_use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=AsyncMock(get=AsyncMock(return_value=None), store=AsyncMock()),
        semantic_cache=AsyncMock(find_similar=AsyncMock(return_value=None), store=AsyncMock()),
        settings=settings,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=AsyncMock(
            spec=ConversationSessionRepository,
            find_by_id=AsyncMock(return_value=None),
        ),
        query_rewriter=mock_rewriter,
    )

    # 1. AskUseCase에서 프리픽스 방출하지 않음 확인
    command = AskCommand(question="단독 질문입니다.")
    chunks = [c async for c in ask_use_case.execute(command)]
    assert not any(c.startswith("__REWRITTEN_QUERY:") for c in chunks)

    # 2. Consumer 처리 시 done_data에 rewrittenQuery 미포함 및 세션 rewritten_query=None 확인
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    initial_session = ConversationSession.create("user-1", "단독 질문입니다.")
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock()

    composition = RagComposition(
        ask_use_case=ask_use_case,
        agentic_ask_use_case=MagicMock(spec=AgenticAskUseCase),
        query_complexity_router=router_mock,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        get_session_use_case=MagicMock(spec=GetSessionUseCase),
        get_sessions_use_case=MagicMock(spec=GetSessionsUseCase),
        delete_session_use_case=MagicMock(),
        session_repo=session_repo_mock,
        budget=IterationBudget.of(3, 1000, 5000),
        confidence_threshold=0.8,
        hyde_max_query_words=5,
        guardrail_enabled=False,
    )

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    message = AskRequestedMessage(
        job_id="job-ac3-standalone",
        user_id="user-1",
        session_id="session-ac3",
        question="단독 질문입니다.",
    )
    await consumer._process(message)

    done_events = [c for c in redis_mock.xadd.await_args_list if c.args[1].get("type") == "done"]
    assert len(done_events) == 1
    # done_data에 rewrittenQuery 키가 없거나 None이어야 함
    raw_data = done_events[0].args[1].get("data")
    if raw_data:
        parsed_done = json.loads(raw_data)
        assert parsed_done.get("rewrittenQuery") is None

    # 세션 턴 및 DTO에서 None 확인
    saved_session: ConversationSession = session_repo_mock.update.call_args[0][0]
    assistant_turn = saved_session.turns[-1]
    assert assistant_turn.rewritten_query is None

    dto = SessionTurnOut.from_domain(assistant_turn)
    assert dto.rewritten_query is None
    assert dto.model_dump(by_alias=True)["rewrittenQuery"] is None


def test_ac4_boundary_legacy_session_record_loads_safely_without_rewritten_query() -> None:
    """수용 기준 4 (경계 케이스):
    Given rewrittenQuery 필드가 저장되지 않은 과거 세션 데이터(레거시 세션)를 불러왔을 때
    When 세션 상세 조회를 실행하면
    Then 에러 없이 세션이 정상 로드되고 rewrittenQuery가 없는 일반 메시지로 정상 렌더링된다.
    """
    now = datetime.now(UTC)
    legacy_doc = {
        "sessionId": "session-legacy-ac4",
        "userId": "user-legacy-ac4",
        "title": "레거시 RAG 대화",
        "turns": [
            {
                "role": "user",
                "content": "과거 질문",
                "createdAt": now,
            },
            {
                "role": "assistant",
                "content": "과거 답변",
                "createdAt": now,
                "confidence": 0.82,
                "missing": [],
                # 'rewrittenQuery' 키 없음
            },
        ],
        "createdAt": now,
        "updatedAt": now,
        "isBookmarked": False,
    }

    # 1. MongoDB 도메인 복원 에러 없음 검증
    session = ConversationSessionRepository._to_domain(legacy_doc)
    assert len(session.turns) == 2
    assert session.turns[0].rewritten_query is None
    assert session.turns[1].rewritten_query is None

    # 2. 세션 상세 응답 DTO 변환 시 rewrittenQuery: None 반환 검증
    turn_out = SessionTurnOut.from_domain(session.turns[1])
    assert turn_out.rewritten_query is None
    dumped = turn_out.model_dump(by_alias=True)
    assert dumped["rewrittenQuery"] is None
