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
async def test_ask_requested_consumer_complex_publishes_progress():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    agentic_use_case_mock = MagicMock(spec=AgenticAskUseCase)

    async def fake_agentic_execute(command) -> AsyncIterator[str]:
        if command.on_progress:
            await command.on_progress(
                {"iteration": 1, "phase": "searching", "confidence": 0.0, "missing": []}
            )
            await command.on_progress(
                {"iteration": 1, "phase": "generating", "confidence": 0.0, "missing": []}
            )
            await command.on_progress(
                {"iteration": 1, "phase": "critiquing", "confidence": 0.9, "missing": []}
            )
        yield "답변입니다."

    agentic_use_case_mock.execute.side_effect = fake_agentic_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "complex"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=None)
    session_repo_mock.persist = AsyncMock(return_value=None)
    session_repo_mock.update = AsyncMock(return_value=None)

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
        job_id="test-job-456",
        user_id="user-1",
        question="복잡한 에이전틱 질의",
    )
    await consumer._process(message)

    # redis xadd 호출 확인: progress 이벤트들이 발행되었는지
    progress_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "progress"
    ]
    assert len(progress_calls) == 3

    assert json.loads(progress_calls[0].args[1]["data"]) == {
        "iteration": 1,
        "phase": "searching",
        "confidence": 0.0,
        "missing": [],
    }
    assert json.loads(progress_calls[1].args[1]["data"]) == {
        "iteration": 1,
        "phase": "generating",
        "confidence": 0.0,
        "missing": [],
    }
    assert json.loads(progress_calls[2].args[1]["data"]) == {
        "iteration": 1,
        "phase": "critiquing",
        "confidence": 0.9,
        "missing": [],
    }


@pytest.mark.asyncio
async def test_ask_requested_consumer_simple_publishes_searching_and_generating_progress():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_ask_execute(_command) -> AsyncIterator[str]:
        yield "단순 답변입니다."

    ask_use_case_mock.execute.side_effect = fake_ask_execute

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
        job_id="test-job-789",
        user_id="user-1",
        question="단순 질의",
    )
    await consumer._process(message)

    # redis xadd 호출 확인: 단순 경로도 searching → generating 진행 이벤트를 발행해야 함
    progress_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "progress"
    ]
    assert len(progress_calls) == 2
    assert json.loads(progress_calls[0].args[1]["data"]) == {
        "iteration": 0,
        "phase": "searching",
    }
    assert json.loads(progress_calls[1].args[1]["data"]) == {
        "iteration": 0,
        "phase": "generating",
    }

    # redis xadd 호출 확인: done 이벤트가 메타데이터 없이 발행되었는지
    done_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    assert "data" not in done_calls[0].args[1]


@pytest.mark.asyncio
async def test_ask_requested_consumer_appends_sources_to_session():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    sources_data = [
        {"fileName": "test.pdf", "chunkIndex": 0, "documentId": "doc-1", "snippet": "테스트 요약"}
    ]

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_ask_execute(_command) -> AsyncIterator[str]:
        yield f"__SOURCES:{json.dumps(sources_data)}"
        yield "답변입니다."

    ask_use_case_mock.execute.side_effect = fake_ask_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    initial_session = ConversationSession.create("user-1", "질문입니다")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.persist = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock(return_value=initial_session)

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
        job_id="test-job-999",
        user_id="user-1",
        question="질문입니다",
        session_id=initial_session.get_session_id(),
    )
    await consumer._process(message)

    # session_repo.update 호출 인자 검증
    session_repo_mock.update.assert_awaited_once()
    updated_session = session_repo_mock.update.await_args[0][0]
    assert len(updated_session.turns) == 2
    assert updated_session.turns[1].role == "assistant"
    assert updated_session.turns[1].content == "답변입니다."
    assert updated_session.turns[1].sources == sources_data
    assert updated_session.turns[1].confidence is None
    assert updated_session.turns[1].missing is None


@pytest.mark.asyncio
async def test_ask_requested_consumer_complex_publishes_done_with_metadata():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    agentic_use_case_mock = MagicMock(spec=AgenticAskUseCase)

    async def fake_agentic_execute(command) -> AsyncIterator[str]:
        if command.on_progress:
            await command.on_progress(
                {"iteration": 1, "phase": "searching", "confidence": 0.0, "missing": []}
            )
            await command.on_progress(
                {"iteration": 1, "phase": "generating", "confidence": 0.0, "missing": []}
            )
            await command.on_progress(
                {
                    "iteration": 1,
                    "phase": "critiquing",
                    "confidence": 0.85,
                    "missing": ["추가 설명"],
                }
            )
        yield "답변입니다."

    agentic_use_case_mock.execute.side_effect = fake_agentic_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "complex"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    initial_session = ConversationSession.create("user-1", "질문입니다")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.persist = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock(return_value=initial_session)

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
        job_id="test-job-complex-done",
        user_id="user-1",
        question="복잡한 에이전틱 질의",
    )
    await consumer._process(message)

    # redis xadd 호출 확인: done 이벤트에 confidence, missing, iterations 메타데이터가 포함되었는지
    done_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    assert "data" in done_calls[0].args[1]
    done_data = json.loads(done_calls[0].args[1]["data"])
    assert done_data == {
        "confidence": 0.85,
        "missing": ["추가 설명"],
        "iterations": 1,
        "refinedQueries": [],
        "isBudgetExhausted": False,
    }


@pytest.mark.asyncio
async def test_ask_requested_consumer_complex_multiple_iterations_publishes_latest_iteration():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    agentic_use_case_mock = MagicMock(spec=AgenticAskUseCase)

    async def fake_agentic_execute(command) -> AsyncIterator[str]:
        if command.on_progress:
            # 1회차 진행 및 비평 불만족
            await command.on_progress(
                {"iteration": 1, "phase": "searching", "confidence": 0.0, "missing": []}
            )
            await command.on_progress(
                {"iteration": 1, "phase": "generating", "confidence": 0.0, "missing": []}
            )
            await command.on_progress(
                {
                    "iteration": 1,
                    "phase": "critiquing",
                    "confidence": 0.5,
                    "missing": ["상세 정보 필요"],
                }
            )
            await command.on_progress(
                {
                    "iteration": 1,
                    "phase": "refining",
                    "confidence": 0.5,
                    "missing": ["상세 정보 필요"],
                }
            )
            # 2회차 재검색 및 비평 만족
            await command.on_progress(
                {"iteration": 2, "phase": "searching", "confidence": 0.5, "missing": []}
            )
            await command.on_progress(
                {"iteration": 2, "phase": "generating", "confidence": 0.5, "missing": []}
            )
            await command.on_progress(
                {"iteration": 2, "phase": "critiquing", "confidence": 0.95, "missing": []}
            )
        yield "개선된 2회차 최종 답변입니다."

    agentic_use_case_mock.execute.side_effect = fake_agentic_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "complex"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    initial_session = ConversationSession.create("user-1", "복합 질의")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.persist = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock(return_value=initial_session)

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
        job_id="test-job-complex-multi-iteration",
        user_id="user-1",
        question="복합 질의",
    )
    await consumer._process(message)

    done_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    assert "data" in done_calls[0].args[1]
    done_data = json.loads(done_calls[0].args[1]["data"])
    assert done_data == {
        "confidence": 0.95,
        "missing": [],
        "iterations": 2,
        "refinedQueries": [],
        "isBudgetExhausted": False,
    }

    session_repo_mock.persist.assert_awaited_once()
    session_repo_mock.update.assert_not_awaited()
    persisted_session = session_repo_mock.persist.await_args[0][0]
    assert len(persisted_session.turns) == 2
    assert persisted_session.turns[0].iterations is None
    assert persisted_session.turns[1].role == "assistant"
    assert persisted_session.turns[1].content == "개선된 2회차 최종 답변입니다."
    assert persisted_session.turns[1].confidence == 0.95
    assert persisted_session.turns[1].missing == []
    assert persisted_session.turns[1].iterations == 2


@pytest.mark.asyncio
async def test_ask_requested_consumer_cancelled_stops_token_streaming():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()

    # 첫 토큰 이후 취소 플래그가 설정된 상황을 모사
    # get(f"job:{job_id}:cancelled") 호출 시 1회차는 None, 2회차는 b"1" (또는 "true")
    redis_mock.get = AsyncMock(side_effect=[None, b"1", b"1"])

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_ask_execute(_command) -> AsyncIterator[str]:
        yield "첫번째 토큰 "
        yield "두번째 토큰 "
        yield "세번째 토큰 "

    ask_use_case_mock.execute.side_effect = fake_ask_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    initial_session = ConversationSession.create("user-1", "질문입니다")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.persist = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock(return_value=initial_session)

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
        job_id="test-job-cancel-123",
        user_id="user-1",
        question="질문입니다",
        session_id=initial_session.get_session_id(),
    )
    await consumer._process(message)

    # 토큰 발행은 첫번째 토큰만 이루어져야 함
    token_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "token"
    ]
    assert len(token_calls) == 1
    assert token_calls[0].args[1]["data"] == "첫번째 토큰 "

    # 세션 저장은 중단 시점까지 수집된 "첫번째 토큰 "과 is_cancelled=True로 완료되어야 함
    session_repo_mock.update.assert_awaited_once()
    updated_session = session_repo_mock.update.await_args[0][0]
    assert len(updated_session.turns) == 2
    assert updated_session.turns[1].content == "첫번째 토큰 "
    assert updated_session.turns[1].is_cancelled is True

    # done 이벤트가 정상 발행되어야 함
    done_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1


@pytest.mark.asyncio
async def test_ask_requested_consumer_cancelled_before_first_chunk():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()

    # 스트림 진입 전부터 이미 취소 플래그가 설정되어 있는 상황
    redis_mock.get = AsyncMock(return_value=b"1")

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_ask_execute(_command) -> AsyncIterator[str]:
        yield "첫번째 토큰 "
        yield "두번째 토큰 "

    ask_use_case_mock.execute.side_effect = fake_ask_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    initial_session = ConversationSession.create("user-1", "질문입니다")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.persist = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock(return_value=initial_session)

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
        job_id="test-job-cancel-immediate",
        user_id="user-1",
        question="질문입니다",
        session_id=initial_session.get_session_id(),
    )
    await consumer._process(message)

    # 토큰 발행이 전혀 되지 않아야 함
    token_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "token"
    ]
    assert len(token_calls) == 0

    # 수집된 토큰이 없더라도 취소 안내 문구와 is_cancelled=True로 세션에 영속화되어야 함
    session_repo_mock.update.assert_awaited_once()
    updated_session = session_repo_mock.update.await_args[0][0]
    assert len(updated_session.turns) == 2
    assert updated_session.turns[1].content == "답변 생성이 중단되었습니다."
    assert updated_session.turns[1].is_cancelled is True

    # done 이벤트는 발행되어야 함
    done_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1


@pytest.mark.asyncio
async def test_ask_requested_consumer_complex_cancelled_persists_cancellation():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    # 첫 청크 이후 취소 감지
    redis_mock.get = AsyncMock(side_effect=[None, b"1", b"1"])

    agentic_use_case_mock = MagicMock(spec=AgenticAskUseCase)

    async def fake_agentic_execute(_command) -> AsyncIterator[str]:
        yield "에이전틱 첫 토큰 "
        yield "에이전틱 두번째 토큰 "

    agentic_use_case_mock.execute.side_effect = fake_agentic_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "complex"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    initial_session = ConversationSession.create("user-1", "복합 질의")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.persist = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock(return_value=initial_session)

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
        job_id="test-job-cancel-complex",
        user_id="user-1",
        question="복합 질의",
        session_id=initial_session.get_session_id(),
    )
    await consumer._process(message)

    # 토큰 발행은 첫번째 청크만
    token_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "token"
    ]
    assert len(token_calls) == 1
    assert token_calls[0].args[1]["data"] == "에이전틱 첫 토큰 "

    # 세션 저장은 중단 시점까지의 내용과 is_cancelled=True로 영속화
    session_repo_mock.update.assert_awaited_once()
    updated_session = session_repo_mock.update.await_args[0][0]
    assert len(updated_session.turns) == 2
    assert updated_session.turns[1].content == "에이전틱 첫 토큰 "
    assert updated_session.turns[1].is_cancelled is True



@pytest.mark.asyncio
async def test_ask_requested_consumer_complex_persists_confidence_and_missing_to_session():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    agentic_use_case_mock = MagicMock(spec=AgenticAskUseCase)

    async def fake_agentic_execute(command) -> AsyncIterator[str]:
        if command.on_progress:
            await command.on_progress(
                {"iteration": 1, "phase": "searching", "confidence": 0.0, "missing": []}
            )
            await command.on_progress(
                {"iteration": 1, "phase": "generating", "confidence": 0.0, "missing": []}
            )
            await command.on_progress(
                {
                    "iteration": 1,
                    "phase": "critiquing",
                    "confidence": 0.85,
                    "missing": ["추가 설명"],
                }
            )
        yield "에이전틱 답변입니다."

    agentic_use_case_mock.execute.side_effect = fake_agentic_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "complex"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    initial_session = ConversationSession.create("user-1", "복잡한 에이전틱 질문")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.persist = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock(return_value=initial_session)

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
        job_id="test-job-session-confidence",
        user_id="user-1",
        question="복잡한 에이전틱 질문",
        session_id=initial_session.get_session_id(),
    )
    await consumer._process(message)

    session_repo_mock.update.assert_awaited_once()
    updated_session = session_repo_mock.update.await_args[0][0]
    assert len(updated_session.turns) == 2
    assert updated_session.turns[1].role == "assistant"
    assert updated_session.turns[1].content == "에이전틱 답변입니다."
    assert updated_session.turns[1].confidence == 0.85
    assert updated_session.turns[1].missing == ["추가 설명"]
    assert updated_session.turns[1].iterations == 1


@pytest.mark.asyncio
async def test_ask_requested_consumer_simple_persists_confidence_and_publishes_done():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    sources_data = [
        {
            "fileName": "test.pdf",
            "chunkIndex": 0,
            "documentId": "doc-1",
            "snippet": "테스트 요약",
            "score": 0.88,
        }
    ]
    confidence_data = {"confidence": 0.88, "missing": []}

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_ask_execute(_command) -> AsyncIterator[str]:
        yield f"__SOURCES:{json.dumps(sources_data)}"
        yield f"__CONFIDENCE:{json.dumps(confidence_data)}"
        yield "단순 답변입니다."

    ask_use_case_mock.execute.side_effect = fake_ask_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    initial_session = ConversationSession.create("user-1", "질문입니다")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.persist = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock(return_value=initial_session)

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
        job_id="test-job-simple-confidence",
        user_id="user-1",
        question="질문입니다",
        session_id=initial_session.get_session_id(),
    )
    await consumer._process(message)

    # 1. session_repo.update 검증
    session_repo_mock.update.assert_awaited_once()
    updated_session = session_repo_mock.update.await_args[0][0]
    assert len(updated_session.turns) == 2
    assert updated_session.turns[0].iterations is None
    assert updated_session.turns[1].role == "assistant"
    assert updated_session.turns[1].content == "단순 답변입니다."
    assert updated_session.turns[1].sources == sources_data
    assert updated_session.turns[1].confidence == 0.88
    assert updated_session.turns[1].missing == []
    assert updated_session.turns[1].iterations is None

    # 2. done 이벤트에 confidence 메타데이터 포함 검증
    done_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    assert "data" in done_calls[0].args[1]
    done_data = json.loads(done_calls[0].args[1]["data"])
    assert done_data == {"confidence": 0.88, "missing": []}


@pytest.mark.asyncio
async def test_ask_requested_consumer_simple_persists_confidence_after_streaming_tokens():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    sources_data = [
        {
            "fileName": "test.pdf",
            "chunkIndex": 0,
            "documentId": "doc-1",
            "snippet": "테스트 요약",
            "score": 0.95,
        }
    ]
    confidence_data = {"confidence": 0.85, "missing": []}

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_ask_execute(_command) -> AsyncIterator[str]:
        # 1. 출처 선제 방출
        yield f"__SOURCES:{json.dumps(sources_data)}"
        # 2. 토큰 스트리밍
        yield "답변 "
        yield "내용입니다."
        # 3. 비평 완료 후 신뢰도 방출
        yield f"__CONFIDENCE:{json.dumps(confidence_data)}"

    ask_use_case_mock.execute.side_effect = fake_ask_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    initial_session = ConversationSession.create("user-1", "질문입니다")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.persist = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock(return_value=initial_session)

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
        job_id="test-job-tokens-then-confidence",
        user_id="user-1",
        question="질문입니다",
        session_id=initial_session.get_session_id(),
    )
    await consumer._process(message)

    # session_repo.update 검증
    session_repo_mock.update.assert_awaited_once()
    updated_session = session_repo_mock.update.await_args[0][0]
    assert updated_session.turns[1].content == "답변 내용입니다."
    assert updated_session.turns[1].confidence == 0.85
    assert updated_session.turns[1].missing == []

    # done 이벤트 검증
    done_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    done_data = json.loads(done_calls[0].args[1]["data"])
    assert done_data == {"confidence": 0.85, "missing": []}


@pytest.mark.asyncio
async def test_ask_requested_consumer_simple_persists_zero_confidence_when_no_chunks():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    confidence_data = {"confidence": 0.0, "missing": []}

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_ask_execute(_command) -> AsyncIterator[str]:
        yield f"__CONFIDENCE:{json.dumps(confidence_data, ensure_ascii=False)}"
        yield "근거 없는 답변입니다."

    ask_use_case_mock.execute.side_effect = fake_ask_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    initial_session = ConversationSession.create("user-1", "문서 없는 질문")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.persist = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock(return_value=initial_session)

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
        job_id="test-job-simple-zero-confidence",
        user_id="user-1",
        question="문서 없는 질문",
        session_id=initial_session.get_session_id(),
    )
    await consumer._process(message)

    # 1. session_repo.update 검증
    session_repo_mock.update.assert_awaited_once()
    updated_session = session_repo_mock.update.await_args[0][0]
    assert len(updated_session.turns) == 2
    assert updated_session.turns[1].role == "assistant"
    assert updated_session.turns[1].content == "근거 없는 답변입니다."
    assert updated_session.turns[1].sources is None
    assert updated_session.turns[1].confidence == 0.0
    assert updated_session.turns[1].missing == []

    # 2. done 이벤트에 0.0 confidence 메타데이터 포함 검증
    done_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    assert "data" in done_calls[0].args[1]
    done_data = json.loads(done_calls[0].args[1]["data"])
    assert done_data == {"confidence": 0.0, "missing": []}


async def test_ask_requested_consumer_agentic_cancelled_stops_streaming():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()

    # 첫 토큰은 정상 수신, 두 번째 토큰 수신 시점에서 취소 감지
    redis_mock.get = AsyncMock(side_effect=[None, b"1", b"1"])

    agentic_use_case_mock = MagicMock(spec=AgenticAskUseCase)

    async def fake_agentic_stream(_command) -> AsyncIterator[str]:
        yield "첫번째 토큰 "
        yield "두번째 토큰 "
        yield "세번째 토큰 "

    agentic_use_case_mock.execute.side_effect = fake_agentic_stream

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "complex"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    initial_session = ConversationSession.create("user-1", "복잡한 질문")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.persist = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock(return_value=initial_session)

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
        job_id="test-job-agentic-cancel",
        user_id="user-1",
        question="복잡한 질문",
        session_id=initial_session.get_session_id(),
    )
    await consumer._process(message)

    # 취소로 인해 1개 토큰만 publish_token 되고 이후 토큰은 중단됨
    token_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "token"
    ]
    assert len(token_calls) == 1
    assert token_calls[0].args[1]["data"] == "첫번째 토큰 "

    # 세션에 is_cancelled=True로 영속화되어야 함
    session_repo_mock.update.assert_awaited_once()
    updated_session = session_repo_mock.update.await_args[0][0]
    assert len(updated_session.turns) == 2
    assert updated_session.turns[1].content == "첫번째 토큰 "
    assert updated_session.turns[1].is_cancelled is True


async def test_ask_requested_consumer_complex_persists_latest_multi_turn_sources():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    agentic_use_case_mock = MagicMock(spec=AgenticAskUseCase)

    async def fake_agentic_execute(command) -> AsyncIterator[str]:
        # 1회차 출처 방출
        sources_iter1 = [
            {
                "documentId": "doc-A",
                "chunkIndex": 0,
                "fileName": "a.pdf",
                "snippet": "A",
                "score": 0.7,
            }
        ]
        yield f"__SOURCES:{json.dumps(sources_iter1)}"

        # 2회차 출처 방출 (누적 및 갱신)
        sources_iter2 = [
            {
                "documentId": "doc-A",
                "chunkIndex": 0,
                "fileName": "a.pdf",
                "snippet": "A",
                "score": 0.9,
            },
            {
                "documentId": "doc-B",
                "chunkIndex": 1,
                "fileName": "b.pdf",
                "snippet": "B",
                "score": 0.8,
            },
        ]
        yield f"__SOURCES:{json.dumps(sources_iter2)}"

        yield "최종 다회차 답변입니다."

    agentic_use_case_mock.execute.side_effect = fake_agentic_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "complex"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    initial_session = ConversationSession.create("user-1", "복잡한 에이전틱 질문")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.persist = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock(return_value=initial_session)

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
        job_id="test-job-multi-sources",
        user_id="user-1",
        question="복잡한 에이전틱 질문",
        session_id=initial_session.get_session_id(),
    )
    await consumer._process(message)

    # sources redis 이벤트 발행 확인 (2회 발행되었는지)
    sources_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "sources"
    ]
    assert len(sources_calls) == 2

    # 세션에 최종 저장된 sources는 2회차 누적 출처 목록이어야 함
    session_repo_mock.update.assert_awaited_once()
    updated_session = session_repo_mock.update.await_args[0][0]
    assert len(updated_session.turns) == 2
    assistant_turn = updated_session.turns[1]
    assert assistant_turn.sources is not None
    assert len(assistant_turn.sources) == 2
    assert assistant_turn.sources[0]["documentId"] == "doc-A"
    assert assistant_turn.sources[0]["score"] == 0.9
    assert assistant_turn.sources[1]["documentId"] == "doc-B"


@pytest.mark.asyncio
async def test_ask_requested_consumer_complex_passes_session_id_to_agentic_ask_command():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    captured_commands = []
    agentic_use_case_mock = MagicMock(spec=AgenticAskUseCase)

    async def fake_agentic_execute(command) -> AsyncIterator[str]:
        captured_commands.append(command)
        yield "후속 복합 질문 답변입니다."

    agentic_use_case_mock.execute.side_effect = fake_agentic_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "complex"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    existing_session = ConversationSession.create("user-1", "이전 질문").append_turn(
        "이전 질문", "이전 답변"
    )
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=existing_session)
    session_repo_mock.persist = AsyncMock(return_value=existing_session)
    session_repo_mock.update = AsyncMock(return_value=existing_session)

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
        job_id="test-job-complex-session-id",
        user_id="user-1",
        question="거기서 환불 조건과 해지 절차를 비교해 줘",
        session_id=existing_session.get_session_id(),
        conversation_history=None,
    )
    await consumer._process(message)

    assert len(captured_commands) == 1
    assert captured_commands[0].session_id == existing_session.get_session_id()


@pytest.mark.asyncio
async def test_ask_requested_consumer_complex_passes_none_session_id_when_session_not_found():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    captured_commands = []
    agentic_use_case_mock = MagicMock(spec=AgenticAskUseCase)

    async def fake_agentic_execute(command) -> AsyncIterator[str]:
        captured_commands.append(command)
        yield "세션 미존재 복합 질문 답변입니다."

    agentic_use_case_mock.execute.side_effect = fake_agentic_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "complex"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=None)
    session_repo_mock.persist = AsyncMock(return_value=None)
    session_repo_mock.update = AsyncMock(return_value=None)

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
        job_id="test-job-complex-missing-session",
        user_id="user-1",
        question="거기서 환불 조건과 해지 절차를 비교해 줘",
        session_id="missing-session-id",
        conversation_history=None,
    )
    await consumer._process(message)

    session_repo_mock.find_by_id.assert_awaited_once_with("missing-session-id")
    assert len(captured_commands) == 1
    assert captured_commands[0].session_id is None


@pytest.mark.asyncio
async def test_ask_requested_consumer_complex_exhausted_budget_publishes_fallback():
    # 수용 기준 2 엔드투엔드(Consumer + AgenticAskUseCase) 검증:
    # 1회차 실행 중 지식 문서 청크 2건(0.85, 0.72) 검색 후 예산 소진으로 조기 종료 시
    # confidence=0.85, missing=[]이
    # progress 이벤트, done 이벤트, 세션 저장에 온전하게 반영되는지 확인
    from ai_service.knowledge.schemas import (
        SimilaritySearchResult,
        VectorDocumentMetadata,
    )
    from ai_service.prompt.schemas import PromptTemplate
    from ai_service.prompt.service import PromptService
    from ai_service.rag.application.critique_generator_service import (
        CritiqueGeneratorService,
    )
    from ai_service.rag.application.hybrid_search_use_case import (
        HybridSearchResult,
        HybridSearchUseCase,
    )
    from ai_service.rag.application.query_refiner_service import QueryRefinerService

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    chunks = [
        SimilaritySearchResult(
            text="문서 내용 1",
            score=0.72,
            metadata=VectorDocumentMetadata(document_id="doc-1", file_name="f1.pdf", chunk_index=0),
        ),
        SimilaritySearchResult(
            text="문서 내용 2",
            score=0.85,
            metadata=VectorDocumentMetadata(document_id="doc-2", file_name="f2.pdf", chunk_index=1),
        ),
    ]

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    mock_llm_gateway = MagicMock()

    async def fake_stream(_command) -> AsyncIterator[str]:
        yield "답변 내용입니다.\n"

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_prompt_service = AsyncMock(spec=PromptService)
    mock_prompt_service.execute.return_value = PromptTemplate.create(
        "rag-qa-system",
        "Context: {{context}}",
        ["context"],
    )

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_refiner = MagicMock(spec=QueryRefinerService)

    agentic_use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_prompt_service,
        critique_generator=mock_critique,
        query_refiner=mock_refiner,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "complex"

    session = ConversationSession.create("user-1", "복합 질문")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=session)
    session_repo_mock.persist = AsyncMock(return_value=session)
    session_repo_mock.update = AsyncMock(return_value=None)

    composition = RagComposition(
        ask_use_case=MagicMock(spec=AskUseCase),
        agentic_ask_use_case=agentic_use_case,
        query_complexity_router=router_mock,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        get_session_use_case=MagicMock(spec=GetSessionUseCase),
        get_sessions_use_case=MagicMock(spec=GetSessionsUseCase),
        delete_session_use_case=MagicMock(),
        session_repo=session_repo_mock,
        budget=IterationBudget.of(max_iterations=1, token_budget=1, timeout_ms=5000),
        confidence_threshold=0.8,
        hyde_max_query_words=5,
        guardrail_enabled=False,
    )

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    message = AskRequestedMessage(
        job_id="test-job-fallback-confidence",
        user_id="user-1",
        question="1회차 예산 소진 복합 질문",
        session_id=session.get_session_id(),
    )

    await consumer._process(message)

    # 1. progress 이벤트 확인
    progress_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "progress"
    ]
    assert len(progress_calls) >= 2
    last_progress = json.loads(progress_calls[-1].args[1]["data"])
    assert last_progress["confidence"] == 0.0
    assert last_progress["missing"] == []
    assert last_progress["isBudgetExhausted"] is True

    # 2. done 이벤트 확인
    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    done_data = json.loads(done_calls[0].args[1]["data"])
    assert done_data["confidence"] == 0.0
    assert done_data["missing"] == []
    assert done_data["iterations"] == 1
    assert done_data["isBudgetExhausted"] is True
    assert done_data["isBudgetExhausted"] is True

    # 3. session.append_turn 저장 확인
    session_repo_mock.update.assert_awaited_once()
    updated_session: ConversationSession = session_repo_mock.update.await_args.args[0]
    last_turn = updated_session.turns[-1]
    assert last_turn.confidence == 0.0
    assert last_turn.missing == []
    assert last_turn.iterations == 1
    assert last_turn.is_budget_exhausted is True


@pytest.mark.asyncio
async def test_ask_requested_consumer_complex_exhausted_budget_no_chunks_zero_confidence():
    # 수용 기준 3 엔드투엔드 검증: 청크가 0건이고 예산 소진 시 confidence=0.0, 사유 반영 확인
    from ai_service.prompt.schemas import PromptTemplate
    from ai_service.prompt.service import PromptService
    from ai_service.rag.application.critique_generator_service import (
        CritiqueGeneratorService,
    )
    from ai_service.rag.application.hybrid_search_use_case import (
        HybridSearchResult,
        HybridSearchUseCase,
    )
    from ai_service.rag.application.query_refiner_service import QueryRefinerService

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[], query_embedding=[0.1, 0.2]
    )

    mock_llm_gateway = MagicMock()

    async def fake_stream(_command) -> AsyncIterator[str]:
        yield "문서 없이 생성된 답변.\n"

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_prompt_service = AsyncMock(spec=PromptService)
    mock_prompt_service.execute.return_value = PromptTemplate.create(
        "rag-qa-system",
        "Context: {{context}}",
        ["context"],
    )

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_refiner = MagicMock(spec=QueryRefinerService)

    agentic_use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_prompt_service,
        critique_generator=mock_critique,
        query_refiner=mock_refiner,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "complex"

    session = ConversationSession.create("user-1", "문서 없는 복합 질문")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=session)
    session_repo_mock.persist = AsyncMock(return_value=session)
    session_repo_mock.update = AsyncMock(return_value=None)

    composition = RagComposition(
        ask_use_case=MagicMock(spec=AskUseCase),
        agentic_ask_use_case=agentic_use_case,
        query_complexity_router=router_mock,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        get_session_use_case=MagicMock(spec=GetSessionUseCase),
        get_sessions_use_case=MagicMock(spec=GetSessionsUseCase),
        delete_session_use_case=MagicMock(),
        session_repo=session_repo_mock,
        budget=IterationBudget.of(max_iterations=1, token_budget=1, timeout_ms=5000),
        confidence_threshold=0.8,
        hyde_max_query_words=5,
        guardrail_enabled=False,
    )

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    message = AskRequestedMessage(
        job_id="test-job-no-chunks-exhausted",
        user_id="user-1",
        question="문서 없는 1회차 예산 소진 복합 질문",
        session_id=session.get_session_id(),
    )

    await consumer._process(message)

    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    done_data = json.loads(done_calls[0].args[1]["data"])
    assert done_data["confidence"] == 0.0
    assert done_data["missing"] == []
    assert done_data["iterations"] == 1
    assert done_data["isBudgetExhausted"] is True


@pytest.mark.asyncio
async def test_ask_requested_consumer_simple_relays_on_progress_critiquing():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_ask_execute(command) -> AsyncIterator[str]:
        yield (
            "__SOURCES:"
            + json.dumps(
                [
                    {
                        "fileName": "guide.pdf",
                        "chunkIndex": 0,
                        "documentId": "doc-1",
                        "snippet": "문서 내용",
                        "score": 0.9,
                    }
                ]
            )
        )
        yield "단순 답변입니다."
        assert command.on_progress is not None
        await command.on_progress({"iteration": 0, "phase": "critiquing"})
        yield '__CONFIDENCE:{"confidence": 0.87, "missing": []}'

    ask_use_case_mock.execute.side_effect = fake_ask_execute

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
        job_id="test-job-simple-critiquing",
        user_id="user-1",
        question="단순 질의",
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
        {"iteration": 0, "phase": "critiquing"},
    ]

    all_events = [call.args[1] for call in redis_mock.xadd.await_args_list]
    last_token_idx = max(i for i, e in enumerate(all_events) if e.get("type") == "token")
    critiquing_idx = next(
        i
        for i, e in enumerate(all_events)
        if e.get("type") == "progress" and json.loads(e["data"]).get("phase") == "critiquing"
    )
    done_idx = next(i for i, e in enumerate(all_events) if e.get("type") == "done")
    assert last_token_idx < critiquing_idx < done_idx


@pytest.mark.asyncio
async def test_ask_requested_consumer_cancelled_done_event_has_is_cancelled_flag_and_calls_aclose():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(side_effect=[None, b"1"])

    stream_closed = False

    class TrackingStream:
        def __init__(self, items: list[str]) -> None:
            self._items = iter(items)

        def __aiter__(self) -> "TrackingStream":
            return self

        async def __anext__(self) -> str:
            try:
                return next(self._items)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

        async def aclose(self) -> None:
            nonlocal stream_closed
            stream_closed = True

    ask_use_case_mock = MagicMock(spec=AskUseCase)
    ask_use_case_mock.execute.side_effect = lambda _cmd: TrackingStream(
        ["첫번째 토큰 ", "두번째 토큰 ", "세번째 토큰 "]
    )

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    initial_session = ConversationSession.create("user-1", "취소 스트림 정리 질문")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.persist = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock(return_value=initial_session)

    ragas_mock = MagicMock()
    ragas_mock.evaluate = AsyncMock()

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
        ragas_eval_service=ragas_mock,
    )

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    message = AskRequestedMessage(
        job_id="test-job-cancel-aclose",
        user_id="user-1",
        question="취소 스트림 정리 질문",
        session_id=initial_session.get_session_id(),
    )
    await consumer._process(message)

    assert stream_closed is True
    # AskCommand에 is_cancelled 콜백이 전달되었는지 확인
    passed_command = ask_use_case_mock.execute.call_args[0][0]
    assert passed_command.is_cancelled is not None

    updated_session = session_repo_mock.update.await_args[0][0]
    assert updated_session.turns[1].content == "첫번째 토큰 "
    assert updated_session.turns[1].is_cancelled is True

    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    done_data = json.loads(done_calls[0].args[1]["data"])
    assert done_data["isCancelled"] is True
    ragas_mock.evaluate.assert_not_called()


@pytest.mark.asyncio
async def test_ask_requested_consumer_normal_done_event_omits_is_cancelled():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_ask_execute(_cmd) -> AsyncIterator[str]:
        yield "정상 답변"
        yield '__CONFIDENCE:{"confidence": 0.9, "missing": []}'

    ask_use_case_mock.execute.side_effect = fake_ask_execute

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
    await consumer._process(
        AskRequestedMessage(job_id="test-job-normal-done", user_id="user-1", question="정상 질문")
    )

    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    done_data = json.loads(done_calls[0].args[1]["data"])
    assert "isCancelled" not in done_data
    assert done_data == {"confidence": 0.9, "missing": []}


@pytest.mark.asyncio
async def test_ask_requested_consumer_non_streaming_early_cancel_simple_persists_and_skips_ragas():
    from ai_service.core.config import Settings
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

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    cancel_flag = False

    async def fake_redis_get(key: str):
        if key == "job:test-job-early-cancel:cancelled" and cancel_flag:
            return b"1"
        return None

    redis_mock.get = AsyncMock(side_effect=fake_redis_get)

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)

    async def fake_search(_cmd) -> HybridSearchResult:
        nonlocal cancel_flag
        cancel_flag = True
        return HybridSearchResult(chunks=[], query_embedding=[0.1, 0.2])

    hybrid_search.execute.side_effect = fake_search

    llm_gateway = MagicMock(spec=LlmGatewayService)
    prompt_service = AsyncMock(spec=PromptService)
    prompt_service.execute.return_value = PromptTemplate.create(
        "rag-qa-system", "Context: {{context}}\nDate: {{currentDate}}", ["context", "currentDate"]
    )
    llm_cache = AsyncMock()
    llm_cache.get.return_value = None
    semantic_cache = AsyncMock()
    query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    query_rewriter.is_follow_up.return_value = False

    initial_session = ConversationSession.create("user-1", "비스트리밍 취소 질문")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.persist = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock(return_value=initial_session)

    ask_use_case = AskUseCase(
        llm_gateway=llm_gateway,
        hybrid_search=hybrid_search,
        get_active_prompt=prompt_service,
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        settings=Settings(semantic_cache_enabled=False),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo_mock,
        query_rewriter=query_rewriter,
    )

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    ragas_mock = MagicMock()
    ragas_mock.evaluate = AsyncMock()

    composition = RagComposition(
        ask_use_case=ask_use_case,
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
        ragas_eval_service=ragas_mock,
    )

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    await consumer._process(
        AskRequestedMessage(
            job_id="test-job-early-cancel",
            user_id="user-1",
            question="비스트리밍 취소 질문",
            session_id=initial_session.get_session_id(),
        )
    )

    llm_gateway.stream.assert_not_called()
    ragas_mock.evaluate.assert_not_called()

    session_repo_mock.update.assert_awaited_once()
    updated_session = session_repo_mock.update.await_args[0][0]
    assert updated_session.turns[1].content == "답변 생성이 중단되었습니다."
    assert updated_session.turns[1].is_cancelled is True

    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    assert json.loads(done_calls[0].args[1]["data"]) == {"isCancelled": True}


@pytest.mark.asyncio
async def test_ask_requested_consumer_passes_is_cancelled_to_agentic_and_handles_early_cancel():
    from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
    from ai_service.prompt.schemas import PromptTemplate
    from ai_service.prompt.service import PromptService
    from ai_service.rag.application.critique_generator_service import CritiqueGeneratorService
    from ai_service.rag.application.hybrid_search_use_case import (
        HybridSearchResult,
        HybridSearchUseCase,
    )
    from ai_service.rag.application.query_refiner_service import QueryRefinerService

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    cancel_flag = False

    async def fake_redis_get(key: str):
        if key == "job:test-job-agentic-early-cancel:cancelled" and cancel_flag:
            return b"1"
        return None

    redis_mock.get = AsyncMock(side_effect=fake_redis_get)

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)

    async def fake_search(_cmd) -> HybridSearchResult:
        nonlocal cancel_flag
        cancel_flag = True
        return HybridSearchResult(chunks=[], query_embedding=[0.1, 0.2])

    hybrid_search.execute.side_effect = fake_search

    llm_gateway = MagicMock(spec=LlmGatewayService)
    prompt_service = AsyncMock(spec=PromptService)
    prompt_service.execute.return_value = PromptTemplate.create(
        "rag-qa-system", "Context: {{context}}\nDate: {{currentDate}}", ["context", "currentDate"]
    )
    critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    query_refiner = MagicMock(spec=QueryRefinerService)

    initial_session = ConversationSession.create("user-1", "에이전틱 검색 후 취소")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.persist = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock(return_value=initial_session)

    agentic_use_case = AgenticAskUseCase(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        get_active_prompt=prompt_service,
        critique_generator=critique_generator,
        query_refiner=query_refiner,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "complex"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    ragas_mock = MagicMock()
    ragas_mock.evaluate = AsyncMock()

    composition = RagComposition(
        ask_use_case=MagicMock(spec=AskUseCase),
        agentic_ask_use_case=agentic_use_case,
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
        ragas_eval_service=ragas_mock,
    )

    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)
    await consumer._process(
        AskRequestedMessage(
            job_id="test-job-agentic-early-cancel",
            user_id="user-1",
            question="에이전틱 검색 후 취소",
            session_id=initial_session.get_session_id(),
        )
    )

    llm_gateway.stream.assert_not_called()
    critique_generator.generate.assert_not_called()
    ragas_mock.evaluate.assert_not_called()

    updated_session = session_repo_mock.update.await_args[0][0]
    assert updated_session.turns[1].content == "답변 생성이 중단되었습니다."
    assert updated_session.turns[1].is_cancelled is True

    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    done_data = json.loads(done_calls[0].args[1]["data"])
    assert done_data["isCancelled"] is True


@pytest.mark.asyncio
async def test_ask_requested_consumer_isolates_redis_cancel_check_exception(
    caplog: pytest.LogCaptureFixture,
):
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(side_effect=RuntimeError("redis connection reset"))

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_ask_execute(_cmd) -> AsyncIterator[str]:
        yield "첫번째 "
        yield "두번째"

    ask_use_case_mock.execute.side_effect = fake_ask_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    initial_session = ConversationSession.create("user-1", "Redis 예외 테스트")
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=initial_session)
    session_repo_mock.persist = AsyncMock(return_value=initial_session)
    session_repo_mock.update = AsyncMock(return_value=initial_session)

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

    with caplog.at_level("WARNING"):
        await consumer._process(
            AskRequestedMessage(
                job_id="test-job-redis-error",
                user_id="user-1",
                question="Redis 예외 테스트",
                session_id=initial_session.get_session_id(),
            )
        )

    token_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "token"
    ]
    assert [c.args[1]["data"] for c in token_calls] == ["첫번째 ", "두번째"]

    updated_session = session_repo_mock.update.await_args[0][0]
    assert updated_session.turns[1].content == "첫번째 두번째"
    assert updated_session.turns[1].is_cancelled is False

    done_calls = [
        call for call in redis_mock.xadd.await_args_list if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    assert "data" not in done_calls[0].args[1]
    assert any(record.levelname == "WARNING" for record in caplog.records)


@pytest.mark.asyncio
async def test_ask_requested_consumer_new_session_simple_lazy_persist_and_session_before_done():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    captured_commands = []
    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_ask_execute(command) -> AsyncIterator[str]:
        captured_commands.append(command)
        yield "첫번째 "
        yield "답변입니다."

    ask_use_case_mock.execute.side_effect = fake_ask_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=None)
    session_repo_mock.persist = AsyncMock(side_effect=lambda session: session)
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
    await consumer._process(
        AskRequestedMessage(
            job_id="test-job-new-simple",
            user_id="user-1",
            question="새 대화 단순 질문",
            session_id=None,
        )
    )

    assert len(captured_commands) == 1
    assert captured_commands[0].session_id is None

    session_repo_mock.find_by_id.assert_not_awaited()
    session_repo_mock.persist.assert_awaited_once()
    session_repo_mock.update.assert_not_awaited()

    persisted: ConversationSession = session_repo_mock.persist.await_args[0][0]
    assert len(persisted.turns) == 2
    assert persisted.turns[0].role == "user"
    assert persisted.turns[0].content == "새 대화 단순 질문"
    assert persisted.turns[1].role == "assistant"
    assert persisted.turns[1].content == "첫번째 답변입니다."

    events = [call.args[1] for call in redis_mock.xadd.await_args_list]
    session_indices = [i for i, e in enumerate(events) if e.get("type") == "session"]
    token_indices = [i for i, e in enumerate(events) if e.get("type") == "token"]
    done_indices = [i for i, e in enumerate(events) if e.get("type") == "done"]
    assert len(session_indices) == 1
    assert len(done_indices) == 1
    assert events[session_indices[0]]["data"] == persisted.get_session_id()
    assert max(token_indices) < session_indices[0] < done_indices[0]


@pytest.mark.asyncio
async def test_ask_requested_consumer_new_session_complex_lazy_persist_and_none_session_id():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    captured_commands = []
    agentic_use_case_mock = MagicMock(spec=AgenticAskUseCase)

    async def fake_agentic_execute(command) -> AsyncIterator[str]:
        captured_commands.append(command)
        yield "복합 신규 답변입니다."

    agentic_use_case_mock.execute.side_effect = fake_agentic_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "complex"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=None)
    session_repo_mock.persist = AsyncMock(side_effect=lambda session: session)
    session_repo_mock.update = AsyncMock(return_value=None)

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
    await consumer._process(
        AskRequestedMessage(
            job_id="test-job-new-complex",
            user_id="user-1",
            question="새 대화 복합 질문",
            session_id=None,
        )
    )

    assert len(captured_commands) == 1
    assert captured_commands[0].session_id is None

    session_repo_mock.persist.assert_awaited_once()
    session_repo_mock.update.assert_not_awaited()
    persisted: ConversationSession = session_repo_mock.persist.await_args[0][0]
    assert len(persisted.turns) == 2
    assert persisted.turns[1].content == "복합 신규 답변입니다."

    events = [call.args[1] for call in redis_mock.xadd.await_args_list]
    session_indices = [i for i, e in enumerate(events) if e.get("type") == "session"]
    token_indices = [i for i, e in enumerate(events) if e.get("type") == "token"]
    done_indices = [i for i, e in enumerate(events) if e.get("type") == "done"]
    assert len(session_indices) == 1
    assert events[session_indices[0]]["data"] == persisted.get_session_id()
    assert max(token_indices) < session_indices[0] < done_indices[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_after_first_token", [False, True])
async def test_ask_requested_consumer_new_session_exception_skips_persist_and_session_event(
    fail_after_first_token: bool,
):
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_failing_execute(_command) -> AsyncIterator[str]:
        if fail_after_first_token:
            yield "부분 토큰 "
        raise RuntimeError("RAG pipeline failure")

    ask_use_case_mock.execute.side_effect = fake_failing_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=None)
    session_repo_mock.persist = AsyncMock(side_effect=lambda session: session)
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
    raw_payload = json.dumps(
        {
            "jobId": "test-job-new-error",
            "userId": "user-1",
            "question": "실패하는 첫 질문",
        }
    ).encode("utf-8")
    await consumer._handle_record(raw_payload)

    session_repo_mock.persist.assert_not_awaited()
    session_repo_mock.update.assert_not_awaited()

    events = [call.args[1] for call in redis_mock.xadd.await_args_list]
    assert not any(e.get("type") == "session" for e in events)
    error_events = [e for e in events if e.get("type") == "error"]
    assert len(error_events) == 1
    assert "RAG pipeline failure" in error_events[0]["data"]


@pytest.mark.asyncio
async def test_ask_requested_consumer_new_session_empty_uncancelled_skips_persist_and_session():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_empty_execute(_command) -> AsyncIterator[str]:
        if False:
            yield ""

    ask_use_case_mock.execute.side_effect = fake_empty_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=None)
    session_repo_mock.persist = AsyncMock(side_effect=lambda session: session)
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
    await consumer._process(
        AskRequestedMessage(
            job_id="test-job-new-empty",
            user_id="user-1",
            question="빈 응답 질문",
            session_id=None,
        )
    )

    session_repo_mock.persist.assert_not_awaited()
    session_repo_mock.update.assert_not_awaited()

    events = [call.args[1] for call in redis_mock.xadd.await_args_list]
    assert not any(e.get("type") == "session" for e in events)
    assert any(e.get("type") == "done" for e in events)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cancel_side_effect", "expected_content"),
    [
        ([b"1"], "답변 생성이 중단되었습니다."),
        ([None, b"1", b"1"], "부분 답변 "),
    ],
)
async def test_ask_requested_consumer_new_session_cancelled_persists_once_with_done_flag(
    cancel_side_effect: list[bytes | None],
    expected_content: str,
):
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(side_effect=cancel_side_effect)

    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_ask_execute(_command) -> AsyncIterator[str]:
        yield "부분 답변 "
        yield "나머지 답변"

    ask_use_case_mock.execute.side_effect = fake_ask_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=None)
    session_repo_mock.persist = AsyncMock(side_effect=lambda session: session)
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
    await consumer._process(
        AskRequestedMessage(
            job_id="test-job-new-cancel",
            user_id="user-1",
            question="취소된 첫 질문",
            session_id=None,
        )
    )

    session_repo_mock.persist.assert_awaited_once()
    session_repo_mock.update.assert_not_awaited()
    persisted: ConversationSession = session_repo_mock.persist.await_args[0][0]
    assert len(persisted.turns) == 2
    assert persisted.turns[1].content == expected_content
    assert persisted.turns[1].is_cancelled is True

    events = [call.args[1] for call in redis_mock.xadd.await_args_list]
    session_indices = [i for i, e in enumerate(events) if e.get("type") == "session"]
    done_indices = [i for i, e in enumerate(events) if e.get("type") == "done"]
    assert len(session_indices) == 1
    assert len(done_indices) == 1
    assert session_indices[0] < done_indices[0]
    assert events[session_indices[0]]["data"] == persisted.get_session_id()
    done_data = json.loads(events[done_indices[0]]["data"])
    assert done_data["isCancelled"] is True


@pytest.mark.asyncio
async def test_ask_requested_consumer_existing_session_publishes_early_and_skips_update_on_error():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    captured_commands = []
    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_failing_execute(command) -> AsyncIterator[str]:
        captured_commands.append(command)
        raise RuntimeError("existing session error")
        yield ""

    ask_use_case_mock.execute.side_effect = fake_failing_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    existing_session = ConversationSession.create("user-1", "이전 질문").append_turn(
        "이전 질문", "이전 답변"
    )
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=existing_session)
    session_repo_mock.persist = AsyncMock(return_value=existing_session)
    session_repo_mock.update = AsyncMock(return_value=existing_session)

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
    raw_payload = json.dumps(
        {
            "jobId": "test-job-existing-error",
            "userId": "user-1",
            "question": "후속 질문",
            "sessionId": existing_session.get_session_id(),
        }
    ).encode("utf-8")
    await consumer._handle_record(raw_payload)

    assert len(captured_commands) == 1
    assert captured_commands[0].session_id == existing_session.get_session_id()
    session_repo_mock.persist.assert_not_awaited()
    session_repo_mock.update.assert_not_awaited()

    events = [call.args[1] for call in redis_mock.xadd.await_args_list]
    assert events[0] == {"type": "session", "data": existing_session.get_session_id()}
    assert any(e.get("type") == "error" for e in events)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("session_id", "user_id"),
    [
        ("non-existent-session", "user-1"),
        (None, ""),
    ],
)
async def test_ask_requested_consumer_missing_session_or_empty_user_skips_session_persistence(
    session_id: str | None,
    user_id: str,
):
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    captured_commands = []
    ask_use_case_mock = MagicMock(spec=AskUseCase)

    async def fake_ask_execute(command) -> AsyncIterator[str]:
        captured_commands.append(command)
        yield "응답입니다."

    ask_use_case_mock.execute.side_effect = fake_ask_execute

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id = AsyncMock(return_value=None)
    session_repo_mock.persist = AsyncMock(side_effect=lambda session: session)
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
    await consumer._process(
        AskRequestedMessage(
            job_id="test-job-boundary",
            user_id=user_id,
            question="경계 테스트 질문",
            session_id=session_id,
        )
    )

    assert len(captured_commands) == 1
    assert captured_commands[0].session_id is None
    if session_id is not None:
        session_repo_mock.find_by_id.assert_awaited_once_with(session_id)
    else:
        session_repo_mock.find_by_id.assert_not_awaited()
    session_repo_mock.persist.assert_not_awaited()
    session_repo_mock.update.assert_not_awaited()

    events = [call.args[1] for call in redis_mock.xadd.await_args_list]
    assert not any(e.get("type") == "session" for e in events)
    assert any(e.get("type") == "done" for e in events)



