import json
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest
from redis.asyncio import Redis

from ai_service.knowledge.schemas import (
    SimilaritySearchResult,
    VectorDocumentMetadata,
)
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.schemas import GatewayCallCommand
from ai_service.prompt.schemas import PromptTemplate
from ai_service.prompt.service import PromptService
from ai_service.rag.application.agentic_ask_use_case import (
    MAX_PREVIOUS_ANSWER_CHARS,
    RAG_PROMPT_NAME,
    RAG_SECURITY_POLICY_CLAUSE,
    AgenticAskUseCase,
)
from ai_service.rag.application.ask_use_case import AskUseCase
from ai_service.rag.application.command.agentic_ask_command import AgenticAskCommand
from ai_service.rag.application.critique_generator_service import (
    CRITIQUE_PROMPT_NAME,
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
    Critique,
    GuardrailVerdict,
    IterationBudget,
)


def _make_prompt_service() -> AsyncMock:
    mock = AsyncMock(spec=PromptService)
    mock.execute.return_value = PromptTemplate.create(
        RAG_PROMPT_NAME,
        "Context:\n{{context}}\nDate: {{currentDate}}",
        ["context", "currentDate"],
    )
    return mock


def _make_chunk(
    document_id: str,
    chunk_index: int,
    score: float,
    text: str,
    file_name: str | None = None,
) -> SimilaritySearchResult:
    return SimilaritySearchResult(
        text=text,
        score=score,
        metadata=VectorDocumentMetadata(
            document_id=document_id,
            file_name=file_name or f"{document_id}.pdf",
            chunk_index=chunk_index,
        ),
    )


def _make_routing_gateway(
    *,
    answer_streams: list[list[str]],
    critique_streams: list[list[str]],
) -> tuple[MagicMock, list[GatewayCallCommand], list[GatewayCallCommand]]:
    """RAG 답변 스트림과 실제 CritiqueGeneratorService 비평 스트림을 분리 캡처한다."""
    answer_cmds: list[GatewayCallCommand] = []
    critique_cmds: list[GatewayCallCommand] = []
    answer_idx = 0
    critique_idx = 0

    mock = MagicMock(spec=LlmGatewayService)

    async def fake_stream(command: GatewayCallCommand) -> AsyncIterator[str]:
        nonlocal answer_idx, critique_idx
        if command.feature == CRITIQUE_PROMPT_NAME:
            critique_cmds.append(command)
            tokens = critique_streams[critique_idx]
            critique_idx += 1
        else:
            answer_cmds.append(command)
            tokens = answer_streams[answer_idx]
            answer_idx += 1
        for token in tokens:
            yield token

    mock.stream.side_effect = fake_stream
    return mock, answer_cmds, critique_cmds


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
async def test_spec133_ac1_second_iter_sorts_chunks_in_llm_and_critique() -> None:
    """SPEC-133 AC1: 1회차 doc-A(0.75) + 2회차 doc-B(0.85) 시
    2회차 LLM 컨텍스트와 실제 CritiqueGeneratorService 컨텍스트 모두
    doc-B(0.85) -> doc-A(0.75) 내림차순으로 포함된다.
    """
    chunk_a = _make_chunk("doc-A", 0, 0.75, "환불은 7일 이내 가능합니다.", "doc_a.pdf")
    chunk_b = _make_chunk("doc-B", 1, 0.85, "해지 위약금은 잔여 기간의 10%입니다.", "doc_b.pdf")

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=[chunk_a], query_embedding=[0.1]),
        HybridSearchResult(chunks=[chunk_b], query_embedding=[0.2]),
    ]

    llm_gateway, answer_cmds, critique_cmds = _make_routing_gateway(
        answer_streams=[["1차 환불 안내입니다."], ["해지 위약금은 10%입니다."]],
        critique_streams=[
            [
                json.dumps(
                    {
                        "answered": False,
                        "missing": ["해지 위약금"],
                        "nextQuery": "해지 위약금 규정",
                        "confidence": 0.45,
                    },
                    ensure_ascii=False,
                )
            ],
            [
                json.dumps(
                    {
                        "answered": True,
                        "missing": [],
                        "nextQuery": "",
                        "confidence": 0.94,
                    },
                    ensure_ascii=False,
                )
            ],
        ],
    )

    critique_service = CritiqueGeneratorService(llm_gateway=llm_gateway)
    use_case = AgenticAskUseCase(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=critique_service,
        query_refiner=QueryRefinerService(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    command = AgenticAskCommand(
        question="환불 조건과 해지 위약금을 알려주세요",
        budget=IterationBudget.of(max_iterations=3, token_budget=2000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    emitted = [item async for item in use_case.execute(command)]
    assert len(answer_cmds) == 2
    assert len(critique_cmds) == 2

    # 2회차 LLM 시스템 컨텍스트: doc-B(0.85)가 doc-A(0.75)보다 먼저 등장
    iter2_system = answer_cmds[1].messages[0].content
    assert "해지 위약금은 잔여 기간의 10%입니다." in iter2_system
    assert "환불은 7일 이내 가능합니다." in iter2_system
    assert iter2_system.index("doc_b.pdf (섹션 2)") < iter2_system.index("doc_a.pdf (섹션 1)")

    # 2회차 실제 CritiqueGeneratorService 프롬프트: doc-B(0.85) -> doc-A(0.75) 순서
    iter2_critique_user = critique_cmds[1].messages[1].content
    assert "[출처 1: doc_b.pdf (섹션 2)]" in iter2_critique_user
    assert "[출처 2: doc_a.pdf (섹션 1)]" in iter2_critique_user
    assert iter2_critique_user.index("[출처 1: doc_b.pdf (섹션 2)]") < iter2_critique_user.index(
        "[출처 2: doc_a.pdf (섹션 1)]"
    )

    streamed_text = "".join(item for item in emitted if not item.startswith("__"))
    assert streamed_text == "1차 환불 안내입니다.\n\n해지 위약금은 10%입니다."


@pytest.mark.asyncio
async def test_spec133_ac2_empty_second_search_avoids_critique_fallback() -> None:
    """SPEC-133 AC2: 2회차 보완 검색 결과가 0건(chunks=[])이어도
    1회차 누적 청크가 유지되어 실제 CritiqueGeneratorService가
    not chunks 폴백(confidence=0.0)에 빠지지 않는다.
    """
    chunk_a = _make_chunk("doc-A", 0, 0.78, "유효한 1회차 근거 문서 본문입니다.", "doc_a.pdf")

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=[chunk_a], query_embedding=[0.1]),
        HybridSearchResult(chunks=[], query_embedding=[0.2]),
    ]

    llm_gateway, answer_cmds, critique_cmds = _make_routing_gateway(
        answer_streams=[["1차 답변"], ["2차 보완 답변"]],
        critique_streams=[
            [
                json.dumps(
                    {
                        "answered": False,
                        "missing": ["세부 기준"],
                        "nextQuery": "세부 기준 추가 검색",
                        "confidence": 0.5,
                    },
                    ensure_ascii=False,
                )
            ],
            [
                json.dumps(
                    {
                        "answered": True,
                        "missing": [],
                        "nextQuery": "",
                        "confidence": 0.91,
                    },
                    ensure_ascii=False,
                )
            ],
        ],
    )

    events: list[dict] = []

    async def on_progress(payload: dict) -> None:
        events.append(payload)

    use_case = AgenticAskUseCase(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=CritiqueGeneratorService(llm_gateway=llm_gateway),
        query_refiner=QueryRefinerService(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        on_progress=on_progress,
    )

    command = AgenticAskCommand(
        question="세부 기준 안내",
        budget=IterationBudget.of(max_iterations=3, token_budget=2000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    emitted = [item async for item in use_case.execute(command)]

    # 2회차 chunks=[] 이므로 __SOURCES는 1회차에만 1번 방출됨
    sources_events = [item for item in emitted if item.startswith("__SOURCES:")]
    assert len(sources_events) == 1

    # 2회차 LLM 컨텍스트와 실제 CritiqueGeneratorService 모두 1회차 doc-A를 유지
    assert "유효한 1회차 근거 문서 본문입니다." in answer_cmds[1].messages[0].content
    assert len(critique_cmds) == 2
    assert "유효한 1회차 근거 문서 본문입니다." in critique_cmds[1].messages[1].content

    # not chunks 폴백(confidence=0.0)이 아니라 실제 비평 결과 confidence=0.91이 최종 반영됨
    assert events[-1]["iteration"] == 2
    assert events[-1]["phase"] == "critiquing"
    assert events[-1]["confidence"] == 0.91


@pytest.mark.asyncio
async def test_spec133_ac3_continuation_prompt_and_cumulative_answer_passed_to_real_critique() -> (
    None
):
    """SPEC-133 AC3: 2회차 시스템 프롬프트에 보완 지시·이전 답변·누락 항목이
    보안 정책 앞에 배치되고, 실제 CritiqueGeneratorService는 전체 누적 답변을 평가한다.
    """
    chunk_a = _make_chunk("doc-A", 0, 0.75, "기본 환불 정책 본문", "doc_a.pdf")
    chunk_b = _make_chunk("doc-B", 1, 0.85, "해지 위약금은 10%입니다.", "doc_b.pdf")

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=[chunk_a], query_embedding=[0.1]),
        HybridSearchResult(chunks=[chunk_b], query_embedding=[0.2]),
    ]

    llm_gateway, answer_cmds, critique_cmds = _make_routing_gateway(
        answer_streams=[["1차 요약 답변"], ["해지 위약금은 10%입니다."]],
        critique_streams=[
            [
                json.dumps(
                    {
                        "answered": False,
                        "missing": ["해지 위약금"],
                        "nextQuery": "해지 위약금",
                        "confidence": 0.5,
                    },
                    ensure_ascii=False,
                )
            ],
            [
                json.dumps(
                    {
                        "answered": True,
                        "missing": [],
                        "nextQuery": "",
                        "confidence": 0.95,
                    },
                    ensure_ascii=False,
                )
            ],
        ],
    )

    use_case = AgenticAskUseCase(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=CritiqueGeneratorService(llm_gateway=llm_gateway),
        query_refiner=QueryRefinerService(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    history = [
        {"role": "user", "content": "구독 상품이 무엇인가요?"},
        {"role": "assistant", "content": "월 정기 구독 상품입니다."},
    ]
    command = AgenticAskCommand(
        question="환불과 해지 위약금을 알려주세요",
        budget=IterationBudget.of(max_iterations=3, token_budget=2000, timeout_ms=5000),
        confidence_threshold=0.8,
        conversation_history=history,
    )

    _ = [item async for item in use_case.execute(command)]

    # 2회차 시스템 프롬프트 순서 검증: 컨텍스트 -> 보완 지시 -> 이전 답변 -> 누락 항목 -> 보안 정책
    iter2_system = answer_cmds[1].messages[0].content
    idx_directive = iter2_system.index("[이전 답변 보완 지시]")
    idx_prev = iter2_system.index("1차 요약 답변")
    idx_missing = iter2_system.index("- 해지 위약금")
    idx_policy = iter2_system.index(RAG_SECURITY_POLICY_CLAUSE)
    assert idx_directive < idx_prev < idx_missing < idx_policy
    assert iter2_system.endswith(RAG_SECURITY_POLICY_CLAUSE)

    # messages[1:] 구조 불변 검증
    for cmd in answer_cmds:
        assert [(m.role, m.content) for m in cmd.messages[1:]] == [
            ("user", "구독 상품이 무엇인가요?"),
            ("assistant", "월 정기 구독 상품입니다."),
            ("user", "환불과 해지 위약금을 알려주세요"),
        ]

    # 실제 CritiqueGeneratorService의 2회차 user_prompt에 전체 누적 답변이 전달됨
    iter2_critique_user = critique_cmds[1].messages[1].content
    assert "답변: 1차 요약 답변\n\n해지 위약금은 10%입니다." in iter2_critique_user


@pytest.mark.asyncio
async def test_spec133_ac4_lazy_separator_handles_filtered_outputs_and_middle_empty_iteration() -> (
    None
):
    """SPEC-133 AC4 경계: 스트림 필터로 전량 제거된 회차 및
    3회차 중 2회차가 빈 경우에도 선행·후행·중복 개행이 발생하지 않는다.
    """
    chunk_a = _make_chunk("doc-A", 0, 0.85, "근거 본문")
    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(chunks=[chunk_a], query_embedding=[0.1])

    # 케이스 1: 1회차 출력이 stream_filter에 의해 전량 필터링 -> 2회차 정상 출력
    llm_gw_1, answer_cmds_1, _ = _make_routing_gateway(
        answer_streams=[["Step 1: 내부 사고 과정\n"], ["보완 답변"]],
        critique_streams=[],
    )
    critique_1 = AsyncMock(spec=CritiqueGeneratorService)
    critique_1.generate.side_effect = [
        Critique.of(answered=False, missing=["핵심 답변"], next_query="재검색", confidence=0.0),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.9),
    ]
    use_case_1 = AgenticAskUseCase(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gw_1,
        get_active_prompt=_make_prompt_service(),
        critique_generator=critique_1,
        query_refiner=QueryRefinerService(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )
    emitted_1 = [
        item
        async for item in use_case_1.execute(
            AgenticAskCommand(
                question="질문",
                budget=IterationBudget.of(max_iterations=3, token_budget=2000, timeout_ms=5000),
                confidence_threshold=0.8,
            )
        )
    ]
    streamed_1 = "".join(item for item in emitted_1 if not item.startswith("__"))
    assert streamed_1 == "보완 답변"
    assert "[이전 답변 보완 지시]" not in answer_cmds_1[1].messages[0].content

    # 케이스 2: 1회차 정상 -> 2회차 빈 출력(전량 필터링) -> 3회차 정상 출력
    llm_gw_2, answer_cmds_2, _ = _make_routing_gateway(
        answer_streams=[["1차 답변"], ["Step 2: 필터링될 줄\n"], ["3차 답변"]],
        critique_streams=[],
    )
    critique_2 = AsyncMock(spec=CritiqueGeneratorService)
    critique_2.generate.side_effect = [
        Critique.of(answered=False, missing=["1차 누락"], next_query="질의 2", confidence=0.4),
        Critique.of(answered=False, missing=["2차 누락"], next_query="질의 3", confidence=0.5),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.95),
    ]
    use_case_2 = AgenticAskUseCase(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gw_2,
        get_active_prompt=_make_prompt_service(),
        critique_generator=critique_2,
        query_refiner=QueryRefinerService(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )
    emitted_2 = [
        item
        async for item in use_case_2.execute(
            AgenticAskCommand(
                question="질문",
                budget=IterationBudget.of(max_iterations=4, token_budget=3000, timeout_ms=5000),
                confidence_threshold=0.9,
            )
        )
    ]
    streamed_2 = "".join(item for item in emitted_2 if not item.startswith("__"))
    assert streamed_2 == "1차 답변\n\n3차 답변"
    assert "\n\n\n\n" not in streamed_2

    # 2회차가 비었으므로 2회차 비평은 "1차 답변", 3회차 비평은 "1차 답변\n\n3차 답변"
    assert critique_2.generate.await_args_list[1].args[1] == "1차 답변"
    assert critique_2.generate.await_args_list[2].args[1] == "1차 답변\n\n3차 답변"

    # 3회차 프롬프트에는 2회차 최신 누락 항목("2차 누락")만 반영됨
    iter3_system = answer_cmds_2[2].messages[0].content
    assert "- 2차 누락" in iter3_system
    assert "- 1차 누락" not in iter3_system


@pytest.mark.asyncio
async def test_spec133_ac5_split_token_pii_masking_aligned_across_consumer_and_critique() -> None:
    """SPEC-133 AC5 + AskRequestedConsumer 계약: 토큰 경계에 걸쳐 분할된 PII도
    스트림·세션 저장·비평·2회차 프롬프트 모두에서 동일하게 마스킹된다.
    """
    chunk_a = _make_chunk("doc-A", 0, 0.75, "고객센터 연락처 문서", "contact.pdf")
    chunk_b = _make_chunk("doc-B", 1, 0.88, "운영 시간 안내 문서", "hours.pdf")

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=[chunk_a], query_embedding=[0.1]),
        HybridSearchResult(chunks=[chunk_b], query_embedding=[0.2]),
    ]

    llm_gateway, answer_cmds, critique_cmds = _make_routing_gateway(
        answer_streams=[
            ["담당자: 010-", "1234-", "5678", " / ", "help@corp.co.kr"],
            ["운영 시간은 평일 09:00~18:00입니다."],
        ],
        critique_streams=[
            [
                json.dumps(
                    {
                        "answered": False,
                        "missing": ["운영 시간"],
                        "nextQuery": "고객센터 운영 시간",
                        "confidence": 0.5,
                    },
                    ensure_ascii=False,
                )
            ],
            [
                json.dumps(
                    {
                        "answered": True,
                        "missing": [],
                        "nextQuery": "",
                        "confidence": 0.96,
                    },
                    ensure_ascii=False,
                )
            ],
        ],
    )

    agentic_use_case = AgenticAskUseCase(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=CritiqueGeneratorService(llm_gateway=llm_gateway),
        query_refiner=QueryRefinerService(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    session = ConversationSession.create("user-1", "고객센터 연락처와 운영 시간을 알려주세요")
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=session)
    session_repo.update = AsyncMock()

    consumer, redis_mock = _build_consumer(
        agentic_use_case=agentic_use_case,
        session_repo=session_repo,
        budget=IterationBudget.of(max_iterations=3, token_budget=2000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    await consumer._process(
        AskRequestedMessage(
            job_id="job-spec133-pii",
            question="고객센터 연락처와 운영 시간을 알려주세요",
            session_id=session.get_session_id(),
            user_id="user-1",
            top_k=5,
        )
    )

    expected_iter1 = "담당자: [REDACTED_KR_PHONE] / [REDACTED_EMAIL]"
    expected_full = f"{expected_iter1}\n\n운영 시간은 평일 09:00~18:00입니다."

    # 1. Redis 스트림 발행 토큰 결합 및 done 이벤트 계약 검증
    streamed_to_client = "".join(
        call.args[1]["data"]
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "token"
    )
    assert streamed_to_client == expected_full
    assert "010-1234-5678" not in streamed_to_client
    assert "help@corp.co.kr" not in streamed_to_client

    done_events = _extract_events(redis_mock, "done")
    assert len(done_events) == 1
    assert done_events[0]["confidence"] == 0.96
    assert done_events[0]["missing"] == []
    assert done_events[0]["iterations"] == 2
    assert done_events[0]["refinedQueries"] == ["고객센터 운영 시간"]

    # 2. 세션 저장 답변과 메타데이터 정합성 검증
    session_repo.update.assert_awaited_once()
    saved_session: ConversationSession = session_repo.update.await_args.args[0]
    saved_assistant_turn = saved_session.turns[-1]
    assert saved_assistant_turn.content == expected_full
    assert saved_assistant_turn.confidence == 0.96
    assert saved_assistant_turn.missing == []
    assert saved_assistant_turn.iterations == 2
    assert saved_assistant_turn.refined_queries == ["고객센터 운영 시간"]
    assert saved_assistant_turn.sources is not None
    assert {s["documentId"] for s in saved_assistant_turn.sources} == {"doc-A", "doc-B"}

    # 3. 1회차·2회차 비평 프롬프트 및 2회차 보완 프롬프트 모두 원문 PII 미노출 + 마스킹 일관성
    iter1_critique_user = critique_cmds[0].messages[1].content
    assert f"답변: {expected_iter1}" in iter1_critique_user
    assert "010-1234-5678" not in iter1_critique_user
    assert "help@corp.co.kr" not in iter1_critique_user

    iter2_system = answer_cmds[1].messages[0].content
    assert expected_iter1 in iter2_system
    assert "010-1234-5678" not in iter2_system
    assert "help@corp.co.kr" not in iter2_system

    iter2_critique_user = critique_cmds[1].messages[1].content
    assert f"답변: {expected_full}" in iter2_critique_user
    assert "010-1234-5678" not in iter2_critique_user
    assert "help@corp.co.kr" not in iter2_critique_user


@pytest.mark.asyncio
async def test_spec133_ac6_single_iteration_and_legacy_four_arg_build_messages_compatibility() -> (
    None
):
    """SPEC-133 AC6 + 하위 호환성: 1회차 즉시 충족 시 기존 이벤트 순서를 유지하고,
    _build_messages 기존 4-인자 호출이 호환된다.
    """
    chunk_a = _make_chunk("doc-A", 0, 0.92, "환불 기한은 7일입니다.")
    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(chunks=[chunk_a], query_embedding=[0.1])

    llm_gateway, answer_cmds, _ = _make_routing_gateway(
        answer_streams=[["환불 기한은 7일입니다."]],
        critique_streams=[
            [
                json.dumps(
                    {
                        "answered": True,
                        "missing": [],
                        "nextQuery": "",
                        "confidence": 0.95,
                    },
                    ensure_ascii=False,
                )
            ]
        ],
    )

    events: list[dict] = []

    async def on_progress(payload: dict) -> None:
        events.append(payload)

    use_case = AgenticAskUseCase(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=CritiqueGeneratorService(llm_gateway=llm_gateway),
        query_refiner=QueryRefinerService(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        on_progress=on_progress,
    )

    # 기존 4개 위치 인자 _build_messages 호출 하위 호환성
    legacy_messages = await use_case._build_messages("환불 기한?", [chunk_a], "user-1", None)
    assert "[이전 답변 보완 지시]" not in legacy_messages[0].content
    assert legacy_messages[0].content.endswith(RAG_SECURITY_POLICY_CLAUSE)
    assert legacy_messages[-1].role == "user"
    assert legacy_messages[-1].content == "환불 기한?"

    emitted = [
        item
        async for item in use_case.execute(
            AgenticAskCommand(
                question="환불 기한은?",
                budget=IterationBudget.of(max_iterations=3, token_budget=2000, timeout_ms=5000),
                confidence_threshold=0.8,
            )
        )
    ]
    streamed = "".join(item for item in emitted if not item.startswith("__"))
    assert streamed == "환불 기한은 7일입니다."
    assert "[이전 답변 보완 지시]" not in answer_cmds[0].messages[0].content
    assert [e["phase"] for e in events] == ["searching", "generating", "critiquing", "critiquing"]
    assert events[-1] == {"iteration": 1, "phase": "critiquing", "confidence": 0.95, "missing": []}


@pytest.mark.asyncio
async def test_spec133_boundary_exact_max_previous_answer_chars_and_empty_missing_items() -> None:
    """경계값: previous_answer가 정확히 MAX_PREVIOUS_ANSWER_CHARS일 때 절단하지 않고,
    +1자일 때 '...' 포함 상한으로 절단하며, missing_items가 비어 있으면 누락 항목 섹션을 생략한다.
    """
    use_case = AgenticAskUseCase(
        hybrid_search=AsyncMock(spec=HybridSearchUseCase),
        llm_gateway=MagicMock(spec=LlmGatewayService),
        get_active_prompt=_make_prompt_service(),
        critique_generator=AsyncMock(spec=CritiqueGeneratorService),
        query_refiner=QueryRefinerService(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )
    chunks = [_make_chunk("doc-A", 0, 0.9, "근거 본문")]

    exact_text = "A" * MAX_PREVIOUS_ANSWER_CHARS
    exact_msgs = await use_case._build_messages(
        question="질문",
        chunks=chunks,
        user_id="user-1",
        history=None,
        previous_answer=exact_text,
        missing_items=["", "   "],
    )
    exact_system = exact_msgs[0].content
    assert "[이전 답변 보완 지시]" in exact_system
    assert exact_text in exact_system
    assert f"{'A' * (MAX_PREVIOUS_ANSWER_CHARS - 3)}..." not in exact_system
    assert "보완이 필요한 누락 항목:" not in exact_system

    over_by_one = "B" * (MAX_PREVIOUS_ANSWER_CHARS + 1)
    over_msgs = await use_case._build_messages(
        question="질문",
        chunks=chunks,
        user_id="user-1",
        history=None,
        previous_answer=over_by_one,
        missing_items=[],
    )
    over_system = over_msgs[0].content
    expected_truncated = f"{'B' * (MAX_PREVIOUS_ANSWER_CHARS - 3)}..."
    assert len(expected_truncated) == MAX_PREVIOUS_ANSWER_CHARS
    assert expected_truncated in over_system
    assert over_by_one not in over_system
    assert "보완이 필요한 누락 항목:" not in over_system


@pytest.mark.asyncio
async def test_spec133_boundary_same_document_different_chunk_indices_and_equal_score_tie() -> None:
    """경계값: 동일 문서의 서로 다른 chunk_index는 별도 누적되고,
    동일 키의 동점 재검색은 기존 청크를 유지하며 중복 __SOURCES를 방출하지 않는다.
    """
    chunk_0_v1 = _make_chunk("doc-A", 0, 0.80, "청크 0 최초 본문", "doc_a.pdf")
    chunk_0_tie = _make_chunk("doc-A", 0, 0.80, "청크 0 동점 대체 시도", "doc_a.pdf")
    chunk_1 = _make_chunk("doc-A", 1, 0.82, "청크 1 신규 본문", "doc_a.pdf")

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=[chunk_0_v1], query_embedding=[0.1]),
        HybridSearchResult(chunks=[chunk_0_tie], query_embedding=[0.2]),
        HybridSearchResult(chunks=[chunk_1], query_embedding=[0.3]),
    ]

    llm_gateway, answer_cmds, _ = _make_routing_gateway(
        answer_streams=[["1차"], ["2차"], ["3차"]],
        critique_streams=[],
    )
    critique = AsyncMock(spec=CritiqueGeneratorService)
    critique.generate.side_effect = [
        Critique.of(answered=False, missing=["누락 1"], next_query="질의 2", confidence=0.4),
        Critique.of(answered=False, missing=["누락 2"], next_query="질의 3", confidence=0.6),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.95),
    ]

    use_case = AgenticAskUseCase(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=critique,
        query_refiner=QueryRefinerService(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    emitted = [
        item
        async for item in use_case.execute(
            AgenticAskCommand(
                question="질문",
                budget=IterationBudget.of(max_iterations=4, token_budget=3000, timeout_ms=5000),
                confidence_threshold=0.9,
            )
        )
    ]

    # 1회차(chunk 0 신규)와 3회차(chunk 1 신규)에만 __SOURCES 방출, 2회차 동점은 미방출
    sources_events = [
        json.loads(item[len("__SOURCES:") :]) for item in emitted if item.startswith("__SOURCES:")
    ]
    assert len(sources_events) == 2
    assert len(sources_events[1]) == 2

    # 2회차 동점 재검색에서 기존 청크 0 본문 유지
    iter2_chunks = critique.generate.await_args_list[1].args[2]
    assert len(iter2_chunks) == 1
    assert iter2_chunks[0].text == "청크 0 최초 본문"

    # 3회차에는 같은 doc-A의 chunk 1(0.82)과 chunk 0(0.80)이 점수 내림차순으로 모두 유지
    iter3_chunks = critique.generate.await_args_list[2].args[2]
    assert [(c.metadata.document_id, c.metadata.chunk_index, c.score) for c in iter3_chunks] == [
        ("doc-A", 1, 0.82),
        ("doc-A", 0, 0.80),
    ]
    assert "청크 1 신규 본문" in answer_cmds[2].messages[0].content
    assert "청크 0 최초 본문" in answer_cmds[2].messages[0].content
    assert "청크 0 동점 대체 시도" not in answer_cmds[2].messages[0].content


@pytest.mark.asyncio
async def test_spec133_failure_path_second_iteration_budget_exhausted_and_critique_exception() -> (
    None
):
    """실패 경로: 2회차 0토큰 상태에서 예산 소진 시 후행 개행 없이 안전 종료하고,
    2회차 비평 예외 시 안전 폴백으로 종료한다.
    """
    chunk_a = _make_chunk("doc-A", 0, 0.85, "근거 본문")
    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(chunks=[chunk_a], query_embedding=[0.1])

    # (a) 1회차 정상 출력 후 2회차 토큰이 비어 있고 예산이 소진되는 케이스
    llm_gw_budget, _, _ = _make_routing_gateway(
        answer_streams=[["1차 답변"], []],
        critique_streams=[],
    )
    critique_budget = AsyncMock(spec=CritiqueGeneratorService)
    critique_budget.generate.return_value = Critique.of(
        answered=False, missing=["추가 항목"], next_query="재검색", confidence=0.5
    )

    budget_mock = MagicMock(spec=IterationBudget)
    budget_mock.get_max_iterations.return_value = 3
    # 1회차 내부/종료/반복판정은 모두 False, 2회차 스트리밍 후 판정에서 True
    budget_mock.is_resource_exhausted.side_effect = [False, False, False, False, True]

    budget_events: list[dict] = []

    async def on_budget_progress(payload: dict) -> None:
        budget_events.append(payload)

    use_case_budget = AgenticAskUseCase(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gw_budget,
        get_active_prompt=_make_prompt_service(),
        critique_generator=critique_budget,
        query_refiner=QueryRefinerService(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        on_progress=on_budget_progress,
    )
    emitted_budget = [
        item
        async for item in use_case_budget.execute(
            AgenticAskCommand(
                question="질문",
                budget=budget_mock,
                confidence_threshold=0.8,
            )
        )
    ]
    streamed_budget = "".join(item for item in emitted_budget if not item.startswith("__"))
    assert streamed_budget == "1차 답변"
    assert not streamed_budget.endswith("\n\n")
    confidence_events = [
        json.loads(item[len("__CONFIDENCE:") :])
        for item in emitted_budget
        if item.startswith("__CONFIDENCE:")
    ]
    assert confidence_events == [{"confidence": 0.0, "missing": [], "isBudgetExhausted": True}]
    assert budget_events[-1]["isBudgetExhausted"] is True

    # (b) 2회차 비평 예외 시 안전 폴백 (출력 정합 + confidence=0.0 + refinedQueries 유지)
    llm_gw_err, _, _ = _make_routing_gateway(
        answer_streams=[["1차 답변"], ["2차 답변"]],
        critique_streams=[],
    )
    critique_err = AsyncMock(spec=CritiqueGeneratorService)
    critique_err.generate.side_effect = [
        Critique.of(
            answered=False,
            missing=["추가 항목"],
            next_query="보완 검색어",
            confidence=0.5,
        ),
        RuntimeError("critique gateway timeout"),
    ]
    err_events: list[dict] = []

    async def on_err_progress(payload: dict) -> None:
        err_events.append(payload)

    use_case_err = AgenticAskUseCase(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gw_err,
        get_active_prompt=_make_prompt_service(),
        critique_generator=critique_err,
        query_refiner=QueryRefinerService(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        on_progress=on_err_progress,
    )
    emitted_err = [
        item
        async for item in use_case_err.execute(
            AgenticAskCommand(
                question="질문",
                budget=IterationBudget.of(max_iterations=3, token_budget=2000, timeout_ms=5000),
                confidence_threshold=0.8,
            )
        )
    ]
    streamed_err = "".join(item for item in emitted_err if not item.startswith("__"))
    assert streamed_err == "1차 답변\n\n2차 답변"
    assert err_events[-1] == {
        "iteration": 2,
        "phase": "critiquing",
        "confidence": 0.0,
        "missing": [],
        "refinedQueries": ["보완 검색어"],
    }
