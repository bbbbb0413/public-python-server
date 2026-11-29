import json
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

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
