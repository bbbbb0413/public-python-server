import json
from collections.abc import AsyncIterator
from unittest.mock import ANY, AsyncMock, MagicMock

import pytest
from redis.asyncio import Redis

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
from ai_service.rag.schemas import (
    ConversationSession,
    GuardrailVerdict,
    IterationBudget,
)


@pytest.mark.asyncio
async def test_consumer_simple_handles_rewritten_query_prefix_and_persists() -> None:
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_stream(_command) -> AsyncIterator[str]:
        yield "__REWRITTEN_QUERY:산업안전보건법 적용 대상"
        sources_payload = json.dumps(
            [
                {
                    "fileName": "test.txt",
                    "chunkIndex": 0,
                    "documentId": "doc-1",
                    "snippet": "내용",
                    "score": 0.9,
                }
            ]
        )
        yield f"__SOURCES:{sources_payload}"
        yield '__CONFIDENCE:{"confidence": 0.85, "missing": []}'
        yield "답변 내용입니다."

    ask_use_case_mock.execute.side_effect = fake_stream

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    initial_session = ConversationSession.create("user-1", "그 법률 적용 대상")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock()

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
    )

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    message = AskRequestedMessage(
        job_id="job-simple-rewritten",
        user_id="user-1",
        session_id="session-123",
        question="그 법률 적용 대상",
    )
    await consumer._process(message)

    # 1. token 이벤트 확인 - __REWRITTEN_QUERY가 토큰으로 방출되지 않았는지 확인
    token_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "token"
    ]
    tokens = [c.args[1]["data"] for c in token_calls]
    assert not any("__REWRITTEN_QUERY" in t for t in tokens)

    # 2. done 이벤트 확인 - done_data에 rewrittenQuery 포함
    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    done_data = json.loads(done_calls[0].args[1]["data"])
    assert done_data["rewrittenQuery"] == "산업안전보건법 적용 대상"

    # 3. session.append_turn 및 repository update 확인
    assert session_repo_mock.update.called
    updated_session = session_repo_mock.update.call_args[0][0]
    assistant_turn = updated_session.turns[-1]
    assert assistant_turn.rewritten_query == "산업안전보건법 적용 대상"


@pytest.mark.asyncio
async def test_consumer_complex_captures_rewritten_query_from_first_searching() -> None:
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    agentic_use_case_mock = MagicMock(spec=AgenticAskUseCase)

    async def fake_agentic_execute(command) -> AsyncIterator[str]:
        if command.on_progress:
            # 1회차 searching 단계에서 대화 맥락 재작성 질의가 nextQuery로 방출됨
            await command.on_progress(
                {
                    "iteration": 1,
                    "phase": "searching",
                    "confidence": 0.0,
                    "missing": [],
                    "nextQuery": "산업안전보건법 적용 대상",
                }
            )
            # 1회차 refining 단계에서 추가 정제 질의 방출
            await command.on_progress(
                {
                    "iteration": 1,
                    "phase": "refining",
                    "confidence": 0.4,
                    "missing": ["적용 예외"],
                    "nextQuery": "산업안전보건법 적용 예외 사업장",
                }
            )
            # 2회차 searching
            await command.on_progress(
                {
                    "iteration": 2,
                    "phase": "searching",
                    "confidence": 0.4,
                    "missing": ["적용 예외"],
                    "nextQuery": "산업안전보건법 적용 예외 사업장",
                }
            )
            # 2회차 완료
            await command.on_progress(
                {
                    "iteration": 2,
                    "phase": "critiquing",
                    "confidence": 0.9,
                    "missing": [],
                    "refinedQueries": ["산업안전보건법 적용 예외 사업장"],
                }
            )
        yield "에이전틱 답변입니다."

    agentic_use_case_mock.execute.side_effect = fake_agentic_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "complex"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    initial_session = ConversationSession.create("user-1", "그 법률 적용 대상")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock()

    composition = RagComposition(
        ask_use_case=MagicMock(spec=AskUseCase),
        agentic_ask_use_case=agentic_use_case_mock,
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
    )

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    message = AskRequestedMessage(
        job_id="job-complex-rewritten",
        user_id="user-1",
        session_id="session-123",
        question="그 법률 적용 대상",
    )
    await consumer._process(message)

    # 1. done 이벤트 확인
    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    done_data = json.loads(done_calls[0].args[1]["data"])
    assert done_data["rewrittenQuery"] == "산업안전보건법 적용 대상"
    # 1회차 rewrittenQuery는 refinedQueries에 포함되지 않고 2회차의 정제 쿼리만 포함되어야 함
    assert done_data["refinedQueries"] == ["산업안전보건법 적용 예외 사업장"]

    # 2. session update 확인
    assert session_repo_mock.update.called
    updated_session = session_repo_mock.update.call_args[0][0]
    assistant_turn = updated_session.turns[-1]
    assert assistant_turn.rewritten_query == "산업안전보건법 적용 대상"
    assert assistant_turn.refined_queries == ["산업안전보건법 적용 예외 사업장"]


@pytest.mark.asyncio
async def test_consumer_simple_follow_up_with_real_ask_use_case_emits_progress_sequence() -> None:
    from ai_service.core.config import Settings
    from ai_service.knowledge.schemas import SimilaritySearchResult, VectorDocumentMetadata
    from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
    from ai_service.prompt.schemas import PromptTemplate
    from ai_service.prompt.service import PromptService
    from ai_service.rag.application.conversational_query_rewriter_service import (
        ConversationalQueryRewriter,
    )
    from ai_service.rag.application.critique_generator_service import CritiqueGeneratorService
    from ai_service.rag.application.hybrid_search_use_case import (
        HybridSearchResult,
        HybridSearchUseCase,
    )
    from ai_service.rag.schemas import Critique

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    chunk = SimilaritySearchResult(
        text="산업안전보건법 제3조 적용 범위 본문 내용입니다.",
        score=0.91,
        metadata=VectorDocumentMetadata(
            file_name="industrial_safety.pdf",
            chunk_index=0,
            document_id="doc-safety-01",
        ),
    )
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[chunk], query_embedding=[0.1, 0.2]
    )

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        yield "산업안전보건법의 적용 대상은 "
        yield "모든 사업 또는 사업장입니다."

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_prompt_service = AsyncMock(spec=PromptService)
    mock_prompt_service.execute.return_value = PromptTemplate.create(
        "rag-qa-system", "Context: {{context}}\nDate: {{currentDate}}", ["context", "currentDate"]
    )

    mock_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_rewriter.is_follow_up.return_value = True
    mock_rewriter.rewrite.return_value = "산업안전보건법 적용 대상"

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.91
    )

    initial_session = ConversationSession.create("user-1", "산업안전보건법이란?").append_turn(
        user_content="산업안전보건법이란?",
        assistant_content="근로자의 안전과 보건을 유지·증진하기 위한 법률입니다.",
    )
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock()

    settings = Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=False,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )

    ask_use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_prompt_service,
        llm_cache=AsyncMock(get=AsyncMock(return_value=None), set_with_ttl=AsyncMock()),
        semantic_cache=AsyncMock(find_similar=AsyncMock(return_value=None), store=AsyncMock()),
        settings=settings,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo_mock,
        query_rewriter=mock_rewriter,
        critique_generator=mock_critique_generator,
    )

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
        job_id="job-simple-follow-up-progress",
        user_id="user-1",
        session_id=initial_session.get_session_id(),
        question="그 법률 적용 대상은?",
    )
    await consumer._process(message)

    all_events = [call.args[1] for call in redis_mock.xadd.await_args_list]
    progress_payloads = [
        json.loads(e["data"]) for e in all_events if e.get("type") == "progress"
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

    mock_critique_generator.generate.assert_awaited_once_with(
        "산업안전보건법 적용 대상",
        "산업안전보건법의 적용 대상은 모든 사업 또는 사업장입니다.",
        [chunk],
        "default",
        is_cancelled=ANY,
    )

    done_data = json.loads(all_events[done_idx]["data"])
    assert done_data == {
        "confidence": 0.91,
        "missing": [],
        "rewrittenQuery": "산업안전보건법 적용 대상",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("rewritten_chunk", ["__REWRITTEN_QUERY:", "__REWRITTEN_QUERY:   "])
async def test_consumer_simple_skips_rewritten_query_progress_when_empty_or_whitespace(
    rewritten_chunk: str,
) -> None:
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_stream(_command) -> AsyncIterator[str]:
        yield rewritten_chunk
        yield "답변 내용입니다."

    ask_use_case_mock.execute.side_effect = fake_stream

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
    )

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    message = AskRequestedMessage(
        job_id="job-simple-empty-rewritten",
        user_id="user-1",
        question="단순 질문",
    )
    await consumer._process(message)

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
async def test_consumer_simple_skips_rewritten_query_progress_after_generating_started() -> None:
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_stream(_command) -> AsyncIterator[str]:
        yield "답변 첫 토큰"
        yield "__REWRITTEN_QUERY:늦게 도착한 재작성 검색어"
        yield "답변 두 번째 토큰"

    ask_use_case_mock.execute.side_effect = fake_stream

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
    )

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    message = AskRequestedMessage(
        job_id="job-simple-late-rewritten",
        user_id="user-1",
        question="단순 질문",
    )
    await consumer._process(message)

    progress_payloads = [
        json.loads(call.args[1]["data"])
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "progress"
    ]
    assert progress_payloads == [
        {"iteration": 0, "phase": "searching"},
        {"iteration": 0, "phase": "generating"},
    ]
