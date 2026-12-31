import json
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest
from redis.asyncio import Redis

from ai_service.core.config import Settings
from ai_service.knowledge.schemas import (
    SimilaritySearchResult,
    VectorDocumentMetadata,
)
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.prompt.schemas import PromptTemplate
from ai_service.prompt.service import PromptService
from ai_service.rag.application.agentic_ask_use_case import (
    AgenticAskCommand,
    AgenticAskUseCase,
)
from ai_service.rag.application.ask_use_case import AskUseCase
from ai_service.rag.application.critique_generator_service import (
    Critique,
    CritiqueGeneratorService,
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
from ai_service.rag.application.query_refiner_service import QueryRefinerService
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


def _make_chunks(
    text: str = "환불 기한은 결제일로부터 7일 이내입니다.",
    score: float = 0.91,
    document_id: str = "doc-spec129",
    file_name: str = "policy.pdf",
) -> list[SimilaritySearchResult]:
    return [
        SimilaritySearchResult(
            text=text,
            score=score,
            metadata=VectorDocumentMetadata(
                document_id=document_id,
                file_name=file_name,
                chunk_index=0,
            ),
        )
    ]


def _make_prompt_service() -> AsyncMock:
    mock = AsyncMock(spec=PromptService)
    mock.execute.return_value = PromptTemplate.create(
        "rag-qa-system", "Context: {{context}}", ["context"]
    )
    return mock


def _build_consumer(
    *,
    agentic_use_case: AgenticAskUseCase,
    session_repo: MagicMock,
    budget: IterationBudget,
    confidence_threshold: float = 0.8,
) -> tuple[AskRequestedConsumer, MagicMock]:
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "complex"

    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    composition = RagComposition(
        ask_use_case=MagicMock(spec=AskUseCase),
        agentic_ask_use_case=agentic_use_case,
        query_complexity_router=router_mock,
        rag_validator=validator_mock,
        secret_pii_scanner=SecretPiiScanner(),
        get_session_use_case=MagicMock(spec=GetSessionUseCase),
        get_sessions_use_case=MagicMock(spec=GetSessionsUseCase),
        delete_session_use_case=MagicMock(),
        session_repo=session_repo,
        budget=budget,
        confidence_threshold=confidence_threshold,
        hyde_max_query_words=5,
        guardrail_enabled=False,
    )
    return AskRequestedConsumer("localhost:9092", redis_mock, composition), redis_mock


def _extract_events(redis_mock: MagicMock, event_type: str) -> list[dict]:
    return [
        json.loads(call.args[1]["data"])
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == event_type
    ]


@pytest.mark.asyncio
async def test_spec129_ac1_default_settings_final_iteration_critique_full_contract() -> None:
    """SPEC-129 수용 기준 1 (기본 운영 설정 + Redis progress/done + 세션 저장 계약 검증):
    Given 기본 운영 Settings(max_iterations=2, token_budget=30000, timeout_ms=20000)에서
          1회차 비평은 미충족(0.5, missing=["환불 기한"]), 2회차 비평은 만족(0.92, missing=[])일 때
    When AskRequestedConsumer._process를 실행하면
    Then 비평은 2회, 정제는 1회 호출되고 progress/done/세션 턴 모두
         iterations=2, confidence=0.92, missing=[], isBudgetExhausted=False가 반영된다.
    """
    settings = Settings()
    default_budget = IterationBudget.of(
        settings.agentic_max_iterations,
        settings.agentic_token_budget,
        settings.agentic_timeout_ms,
    )
    assert default_budget.get_max_iterations() == 2

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=_make_chunks(), query_embedding=[0.1, 0.2]
    )

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        yield "환불 기한은 7일 이내입니다."

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.side_effect = [
        Critique.of(
            answered=False,
            missing=["환불 기한"],
            next_query="환불 기한 세부 규정",
            confidence=0.5,
        ),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.92),
    ]

    mock_refiner = MagicMock(spec=QueryRefinerService)
    mock_refiner.refine.return_value = "환불 기한 세부 규정"

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=mock_critique,
        query_refiner=mock_refiner,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    session = ConversationSession.create("user-ac1", "환불 정책 질문")
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=session)
    session_repo.update = AsyncMock(return_value=session)

    consumer, redis_mock = _build_consumer(
        agentic_use_case=use_case,
        session_repo=session_repo,
        budget=default_budget,
        confidence_threshold=0.8,
    )

    await consumer._process(
        AskRequestedMessage(
            job_id="job-spec129-ac1",
            user_id="user-ac1",
            question="환불 기한과 절차를 알려주세요",
            session_id=session.get_session_id(),
        )
    )

    assert mock_critique.generate.await_count == 2
    assert mock_refiner.refine.call_count == 1
    assert _extract_events(redis_mock, "error") == []

    progress_events = _extract_events(redis_mock, "progress")
    assert progress_events[-1] == {
        "iteration": 2,
        "phase": "critiquing",
        "confidence": 0.92,
        "missing": [],
        "refinedQueries": ["환불 기한 세부 규정"],
    }
    assert "isBudgetExhausted" not in progress_events[-1]

    done_events = _extract_events(redis_mock, "done")
    assert len(done_events) == 1
    assert done_events[0]["confidence"] == 0.92
    assert done_events[0]["missing"] == []
    assert done_events[0]["iterations"] == 2
    assert done_events[0]["isBudgetExhausted"] is False
    assert done_events[0]["refinedQueries"] == ["환불 기한 세부 규정"]

    saved_session: ConversationSession = session_repo.update.await_args.args[0]
    turn = saved_session.turns[-1]
    assert turn.confidence == 0.92
    assert turn.missing == []
    assert turn.iterations == 2
    assert turn.is_budget_exhausted is False
    assert turn.refined_queries == ["환불 기한 세부 규정"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answered", "confidence", "missing"),
    [
        (True, 0.91, []),
        (False, 0.52, ["추가 근거 필요"]),
    ],
)
async def test_spec129_ac3_max_iterations_one_consumer_done_and_session(
    answered: bool,
    confidence: float,
    missing: list[str],
) -> None:
    """SPEC-129 수용 기준 3 (AskRequestedConsumer 연동):
    Given max_iterations=1과 충분한 자원 예산이 주어졌을 때
    When AskRequestedConsumer._process를 실행하면
    Then 만족 여부와 무관하게 1회차 비평이 정상 실행되고 정제 없이
         done 이벤트와 세션 턴에 실제 confidence, missing, iterations=1,
         isBudgetExhausted=False가 기록된다.
    """
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=_make_chunks(), query_embedding=[0.1, 0.2]
    )

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        yield "단일 회차 응답입니다."

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.return_value = Critique.of(
        answered=answered,
        missing=missing,
        next_query="보완 검색어",
        confidence=confidence,
    )

    mock_refiner = MagicMock(spec=QueryRefinerService)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=mock_critique,
        query_refiner=mock_refiner,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    session = ConversationSession.create("user-ac3", "단일 회차 질문")
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=session)
    session_repo.update = AsyncMock(return_value=session)

    consumer, redis_mock = _build_consumer(
        agentic_use_case=use_case,
        session_repo=session_repo,
        budget=IterationBudget.of(max_iterations=1, token_budget=30000, timeout_ms=20000),
        confidence_threshold=0.8,
    )

    await consumer._process(
        AskRequestedMessage(
            job_id="job-spec129-ac3",
            user_id="user-ac3",
            question="단일 회차 비평 테스트 질문",
            session_id=session.get_session_id(),
        )
    )

    assert mock_hybrid_search.execute.await_count == 1
    assert mock_critique.generate.await_count == 1
    mock_refiner.refine.assert_not_called()

    progress_events = _extract_events(redis_mock, "progress")
    assert progress_events[-1] == {
        "iteration": 1,
        "phase": "critiquing",
        "confidence": confidence,
        "missing": missing,
    }
    assert "isBudgetExhausted" not in progress_events[-1]

    done_events = _extract_events(redis_mock, "done")
    assert len(done_events) == 1
    assert done_events[0]["confidence"] == confidence
    assert done_events[0]["missing"] == missing
    assert done_events[0]["iterations"] == 1
    assert done_events[0]["isBudgetExhausted"] is False

    saved_session: ConversationSession = session_repo.update.await_args.args[0]
    turn = saved_session.turns[-1]
    assert turn.confidence == confidence
    assert turn.missing == missing
    assert turn.iterations == 1
    assert turn.is_budget_exhausted is False


@pytest.mark.asyncio
async def test_spec129_ac4_first_iteration_timeout_during_generation_skips_critique(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SPEC-129 수용 기준 4 (1회차 생성 중 시간 예산 소진):
    Given 1회차 답변 생성 중 토큰 예산은 충분하지만 elapsed_ms >= timeout_ms에 도달했을 때
    When AgenticAskUseCase.execute를 실행하면
    Then 1회차 비평은 호출되지 않고 __CONFIDENCE(isBudgetExhausted: true) 청크와
         phase="generating", isBudgetExhausted=True 진행 이벤트를 발행하며 종료한다.
    """
    current_time = 10.0

    def fake_monotonic() -> float:
        return current_time

    monkeypatch.setattr(
        "ai_service.rag.application.agentic_ask_use_case.time.monotonic", fake_monotonic
    )

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=_make_chunks(), query_embedding=[0.1, 0.2]
    )

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def slow_stream(_command) -> AsyncIterator[str]:
        nonlocal current_time
        yield "첫 번째 조각 "
        current_time += 5.0  # 정확히 timeout_ms=5000 경계 도달
        yield "두 번째 조각"
        yield "나오면 안 되는 조각"

    mock_llm_gateway.stream.side_effect = slow_stream

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_refiner = MagicMock(spec=QueryRefinerService)

    events: list[dict] = []

    async def on_progress(data: dict) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=mock_critique,
        query_refiner=mock_refiner,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        on_progress=on_progress,
    )

    command = AgenticAskCommand(
        question="1회차 시간 예산 소진 질문",
        budget=IterationBudget.of(max_iterations=2, token_budget=30000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    stream_chunks = [c async for c in use_case.execute(command)]

    mock_critique.generate.assert_not_awaited()
    mock_refiner.refine.assert_not_called()

    text_output = "".join(c for c in stream_chunks if not c.startswith("__"))
    assert "나오면 안 되는 조각" not in text_output

    confidence_chunks = [c for c in stream_chunks if c.startswith("__CONFIDENCE:")]
    assert len(confidence_chunks) == 1
    assert json.loads(confidence_chunks[0][len("__CONFIDENCE:") :]) == {
        "confidence": 0.0,
        "missing": [],
        "isBudgetExhausted": True,
    }

    assert events[-1] == {
        "iteration": 1,
        "phase": "generating",
        "confidence": 0.0,
        "missing": [],
        "isBudgetExhausted": True,
    }


@pytest.mark.asyncio
async def test_spec129_ac4_second_iteration_timeout_during_generation_skips_second_critique(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SPEC-129 수용 기준 4 (2회차 생성 중 시간 예산 소진 + Consumer 연동):
    Given 1회차 비평은 정상 완료(confidence=0.65)되었으나 2회차 답변 생성 중
          토큰은 충분하지만 elapsed_ms >= timeout_ms에 도달했을 때
    When AskRequestedConsumer._process를 실행하면
    Then 2회차 비평은 호출되지 않고 done 이벤트와 세션 턴에
         confidence=0.0, missing=[], isBudgetExhausted=True가 기록된다.
    """
    current_time = 50.0

    def fake_monotonic() -> float:
        return current_time

    monkeypatch.setattr(
        "ai_service.rag.application.agentic_ask_use_case.time.monotonic", fake_monotonic
    )

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=_make_chunks(), query_embedding=[0.1, 0.2]
    )

    call_idx = 0
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        nonlocal call_idx, current_time
        call_idx += 1
        if call_idx == 1:
            current_time += 1.0  # 1회차: 1000ms (예산 내)
            yield "1차 답변입니다."
        else:
            current_time += 4.5  # 2회차: 누적 5500ms >= 5000ms 초과
            yield "2차 답변입니다."

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.return_value = Critique.of(
        answered=False,
        missing=["세부 조건"],
        next_query="세부 조건 보완",
        confidence=0.65,
    )

    mock_refiner = MagicMock(spec=QueryRefinerService)
    mock_refiner.refine.return_value = "세부 조건 보완"

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=mock_critique,
        query_refiner=mock_refiner,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    session = ConversationSession.create("user-ac4-iter2", "2회차 시간 소진 질문")
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=session)
    session_repo.update = AsyncMock(return_value=session)

    consumer, redis_mock = _build_consumer(
        agentic_use_case=use_case,
        session_repo=session_repo,
        budget=IterationBudget.of(max_iterations=2, token_budget=30000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    await consumer._process(
        AskRequestedMessage(
            job_id="job-spec129-ac4-iter2",
            user_id="user-ac4-iter2",
            question="2회차 생성 시간 초과 테스트",
            session_id=session.get_session_id(),
        )
    )

    assert mock_critique.generate.await_count == 1
    assert mock_refiner.refine.call_count == 1

    progress_events = _extract_events(redis_mock, "progress")
    assert progress_events[-1] == {
        "iteration": 2,
        "phase": "generating",
        "confidence": 0.0,
        "missing": [],
        "refinedQueries": ["세부 조건 보완"],
        "isBudgetExhausted": True,
    }

    done_events = _extract_events(redis_mock, "done")
    assert len(done_events) == 1
    assert done_events[0]["confidence"] == 0.0
    assert done_events[0]["missing"] == []
    assert done_events[0]["isBudgetExhausted"] is True
    assert done_events[0]["refinedQueries"] == ["세부 조건 보완"]

    saved_session: ConversationSession = session_repo.update.await_args.args[0]
    turn = saved_session.turns[-1]
    assert turn.confidence == 0.0
    assert turn.missing == []
    assert turn.is_budget_exhausted is True


@pytest.mark.asyncio
async def test_spec129_ac4_post_generation_timeout_with_empty_stream_skips_critique(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SPEC-129 수용 기준 4 경계 케이스 (빈 스트림 + 생성 직후 시간 소진):
    Given 검색 지연으로 이미 elapsed_ms >= timeout_ms에 도달했고 LLM이 빈 스트림을 반환할 때
    When AgenticAskUseCase.execute가 생성 직후 자원 예산을 검사하면
    Then 비평은 생략되고 __CONFIDENCE(isBudgetExhausted: true)와
         phase="generating" 이벤트를 발행한다.
    """
    current_time = 200.0

    def fake_monotonic() -> float:
        return current_time

    monkeypatch.setattr(
        "ai_service.rag.application.agentic_ask_use_case.time.monotonic", fake_monotonic
    )

    async def slow_search(_cmd) -> HybridSearchResult:
        nonlocal current_time
        current_time += 5.5
        return HybridSearchResult(chunks=_make_chunks(), query_embedding=[0.1, 0.2])

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.side_effect = slow_search

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def empty_stream(_command) -> AsyncIterator[str]:
        if False:
            yield ""

    mock_llm_gateway.stream.side_effect = empty_stream

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_refiner = MagicMock(spec=QueryRefinerService)

    events: list[dict] = []

    async def on_progress(data: dict) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=mock_critique,
        query_refiner=mock_refiner,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        on_progress=on_progress,
    )

    command = AgenticAskCommand(
        question="빈 스트림 생성 직후 시간 초과 테스트",
        budget=IterationBudget.of(max_iterations=2, token_budget=30000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    stream_chunks = [c async for c in use_case.execute(command)]

    mock_critique.generate.assert_not_awaited()
    confidence_chunks = [c for c in stream_chunks if c.startswith("__CONFIDENCE:")]
    assert len(confidence_chunks) == 1
    assert json.loads(confidence_chunks[0][len("__CONFIDENCE:") :]) == {
        "confidence": 0.0,
        "missing": [],
        "isBudgetExhausted": True,
    }
    assert events[-1] == {
        "iteration": 1,
        "phase": "generating",
        "confidence": 0.0,
        "missing": [],
        "isBudgetExhausted": True,
    }


@pytest.mark.asyncio
async def test_spec129_ac5_exact_timeout_boundary_after_critique_preserves_result_in_consumer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SPEC-129 수용 기준 5 (정확한 경계값 elapsed_ms == timeout_ms + Consumer 연동):
    Given 1회차 비평이 미충족(0.45, missing=["상세 수수료 표"])으로 완료된 직후
          정확히 elapsed_ms == timeout_ms(5000ms)에 도달했을 때
    When AskRequestedConsumer._process를 실행하면
    Then 2회차 검색·정제를 시작하지 않고 done 이벤트와 세션 턴에
         1회차 실제 비평 결과(0.45, ["상세 수수료 표"])와 isBudgetExhausted=False가 유지된다.
    """
    current_time = 300.0

    def fake_monotonic() -> float:
        return current_time

    monkeypatch.setattr(
        "ai_service.rag.application.agentic_ask_use_case.time.monotonic", fake_monotonic
    )

    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=_make_chunks(), query_embedding=[0.1, 0.2]
    )

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        yield "수수료 기본 안내입니다."

    mock_llm_gateway.stream.side_effect = fake_stream

    async def boundary_critique(_q, _raw, _chunks, _tenant, **_kwargs) -> Critique:
        nonlocal current_time
        current_time += 5.0  # 정확히 elapsed_ms == 5000.0 == timeout_ms
        return Critique.of(
            answered=False,
            missing=["상세 수수료 표"],
            next_query="상세 수수료 표",
            confidence=0.45,
        )

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.side_effect = boundary_critique

    mock_refiner = MagicMock(spec=QueryRefinerService)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=mock_critique,
        query_refiner=mock_refiner,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    session = ConversationSession.create("user-ac5", "비평 타임아웃 경계 질문")
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=session)
    session_repo.update = AsyncMock(return_value=session)

    consumer, redis_mock = _build_consumer(
        agentic_use_case=use_case,
        session_repo=session_repo,
        budget=IterationBudget.of(max_iterations=3, token_budget=30000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    await consumer._process(
        AskRequestedMessage(
            job_id="job-spec129-ac5",
            user_id="user-ac5",
            question="비평 경계 타임아웃 테스트",
            session_id=session.get_session_id(),
        )
    )

    assert mock_hybrid_search.execute.await_count == 1
    assert mock_critique.generate.await_count == 1
    mock_refiner.refine.assert_not_called()

    progress_events = _extract_events(redis_mock, "progress")
    assert progress_events[-1] == {
        "iteration": 1,
        "phase": "critiquing",
        "confidence": 0.45,
        "missing": ["상세 수수료 표"],
    }
    assert "isBudgetExhausted" not in progress_events[-1]

    done_events = _extract_events(redis_mock, "done")
    assert len(done_events) == 1
    assert done_events[0]["confidence"] == 0.45
    assert done_events[0]["missing"] == ["상세 수수료 표"]
    assert done_events[0]["iterations"] == 1
    assert done_events[0]["isBudgetExhausted"] is False

    saved_session: ConversationSession = session_repo.update.await_args.args[0]
    turn = saved_session.turns[-1]
    assert turn.confidence == 0.45
    assert turn.missing == ["상세 수수료 표"]
    assert turn.iterations == 1
    assert turn.is_budget_exhausted is False


@pytest.mark.asyncio
async def test_spec129_ac6_first_iteration_critique_exception_stops_safely_without_refining(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """SPEC-129 수용 기준 6 (1회차 비평 예외 경계 케이스):
    Given max_iterations=2에서 1회차 CritiqueGeneratorService.generate가 RuntimeError를 던질 때
    When AgenticAskUseCase.execute를 실행하면
    Then 2회차로 진행하지 않고 경고 로그(iteration=1) 후 confidence=0.0, missing=[]
         phase="critiquing" 최종 이벤트를 발행하며 안전 종료한다.
    """
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=_make_chunks(), query_embedding=[0.1, 0.2]
    )

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        yield "1회차 정상 스트리밍 답변입니다."

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.side_effect = RuntimeError("1회차 비평 LLM 장애")

    mock_refiner = MagicMock(spec=QueryRefinerService)

    events: list[dict] = []

    async def on_progress(data: dict) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=mock_critique,
        query_refiner=mock_refiner,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        on_progress=on_progress,
    )

    command = AgenticAskCommand(
        question="1회차 비평 예외 테스트",
        budget=IterationBudget.of(max_iterations=2, token_budget=30000, timeout_ms=20000),
        confidence_threshold=0.8,
    )

    with caplog.at_level("WARNING"):
        stream_chunks = [c async for c in use_case.execute(command)]

    text_output = "".join(c for c in stream_chunks if not c.startswith("__"))
    assert text_output == "1회차 정상 스트리밍 답변입니다."
    assert not any(c.startswith("__CONFIDENCE:") for c in stream_chunks)
    assert mock_hybrid_search.execute.await_count == 1
    assert mock_critique.generate.await_count == 1
    mock_refiner.refine.assert_not_called()
    assert any(
        "AgenticAskUseCase 비평 생성 실패 (안전 폴백 적용): iteration=1" in rec.message
        for rec in caplog.records
    )

    assert events[-1] == {
        "iteration": 1,
        "phase": "critiquing",
        "confidence": 0.0,
        "missing": [],
    }
    assert "isBudgetExhausted" not in events[-1]


@pytest.mark.asyncio
async def test_spec129_ac6_critique_exception_in_consumer_handle_record_publishes_done_not_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """SPEC-129 수용 기준 6 (AskRequestedConsumer._handle_record 연동):
    Given 2회차 CritiqueGeneratorService.generate가 RuntimeError를 던질 때
    When AskRequestedConsumer._handle_record가 메시지를 처리하면
    Then 예외가 컨슈머로 전파되어 error 이벤트를 발행하지 않고,
         이미 스트리밍된 토큰과 done(confidence=0.0, missing=[], isBudgetExhausted=False)
         및 세션 턴이 정상 저장된다.
    """
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=_make_chunks(), query_embedding=[0.1, 0.2]
    )

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        yield "스트리밍 완료 답변입니다."

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.side_effect = [
        Critique.of(
            answered=False,
            missing=["추가 조항"],
            next_query="추가 조항 검색",
            confidence=0.4,
        ),
        RuntimeError("Critique LLM 일시 오류"),
    ]

    mock_refiner = MagicMock(spec=QueryRefinerService)
    mock_refiner.refine.return_value = "추가 조항 검색"

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=mock_critique,
        query_refiner=mock_refiner,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    session = ConversationSession.create("user-ac6", "비평 예외 컨슈머 테스트")
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=session)
    session_repo.update = AsyncMock(return_value=session)

    consumer, redis_mock = _build_consumer(
        agentic_use_case=use_case,
        session_repo=session_repo,
        budget=IterationBudget.of(max_iterations=2, token_budget=30000, timeout_ms=20000),
        confidence_threshold=0.8,
    )

    raw_record = json.dumps(
        {
            "jobId": "job-spec129-ac6",
            "userId": "user-ac6",
            "question": "비평 예외 발생 시 컨슈머 보호 검증",
            "sessionId": session.get_session_id(),
        }
    ).encode("utf-8")

    with caplog.at_level("WARNING"):
        await consumer._handle_record(raw_record)

    assert _extract_events(redis_mock, "error") == []
    assert any(
        "AgenticAskUseCase 비평 생성 실패 (안전 폴백 적용): iteration=2" in rec.message
        for rec in caplog.records
    )

    token_calls = [
        call.args[1]["data"]
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "token"
    ]
    assert "".join(token_calls) == "스트리밍 완료 답변입니다.\n\n스트리밍 완료 답변입니다."

    progress_events = _extract_events(redis_mock, "progress")
    assert progress_events[-1] == {
        "iteration": 2,
        "phase": "critiquing",
        "confidence": 0.0,
        "missing": [],
        "refinedQueries": ["추가 조항 검색"],
    }
    assert "isBudgetExhausted" not in progress_events[-1]

    done_events = _extract_events(redis_mock, "done")
    assert len(done_events) == 1
    assert done_events[0]["confidence"] == 0.0
    assert done_events[0]["missing"] == []
    assert done_events[0]["iterations"] == 2
    assert done_events[0]["isBudgetExhausted"] is False
    assert done_events[0]["refinedQueries"] == ["추가 조항 검색"]

    saved_session: ConversationSession = session_repo.update.await_args.args[0]
    turn = saved_session.turns[-1]
    assert turn.content == "스트리밍 완료 답변입니다.\n\n스트리밍 완료 답변입니다."
    assert turn.confidence == 0.0
    assert turn.missing == []
    assert turn.iterations == 2
    assert turn.is_budget_exhausted is False
