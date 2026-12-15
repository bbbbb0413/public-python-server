from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest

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
    RAG_SECURITY_POLICY_CLAUSE,
    AgenticAskUseCase,
)
from ai_service.rag.application.command.agentic_ask_command import (
    AgenticAskCommand,
    ProgressCallback,
)
from ai_service.rag.application.critique_generator_service import CritiqueGeneratorService
from ai_service.rag.application.filter.rag_content_validator import RagContentValidator
from ai_service.rag.application.filter.secret_pii_scanner import SecretPiiScanner
from ai_service.rag.application.hybrid_search_use_case import (
    HybridSearchResult,
    HybridSearchUseCase,
)
from ai_service.rag.application.query_refiner_service import QueryRefinerService
from ai_service.rag.schemas import Critique, IterationBudget


def _make_prompt_service() -> AsyncMock:
    mock = AsyncMock(spec=PromptService)
    mock.execute.return_value = PromptTemplate.create(
        "rag-qa-system",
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


def _make_stream_gateway(
    iteration_tokens: list[list[str]],
) -> tuple[MagicMock, list[GatewayCallCommand]]:
    captured: list[GatewayCallCommand] = []
    call_idx = 0
    mock = MagicMock(spec=LlmGatewayService)

    async def fake_stream(command: GatewayCallCommand) -> AsyncIterator[str]:
        nonlocal call_idx
        captured.append(command)
        tokens = iteration_tokens[call_idx]
        call_idx += 1
        for token in tokens:
            yield token

    mock.stream.side_effect = fake_stream
    return mock, captured


def _make_use_case(
    *,
    hybrid_search: AsyncMock,
    llm_gateway: MagicMock,
    critique_generator: AsyncMock,
    query_refiner: MagicMock | None = None,
    on_progress: ProgressCallback | None = None,
) -> AgenticAskUseCase:
    refiner = query_refiner or MagicMock(spec=QueryRefinerService)
    if query_refiner is None:
        refiner.refine.return_value = "보완 검색 질의"
    return AgenticAskUseCase(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=critique_generator,
        query_refiner=refiner,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        on_progress=on_progress,
    )


@pytest.mark.asyncio
async def test_multi_iteration_accumulates_chunks_and_preserves_on_empty_search() -> None:
    chunk_a_v1 = _make_chunk("doc-A", 0, 0.75, "문서 A 1차 본문", "doc_a.pdf")
    chunk_a_v2 = _make_chunk("doc-A", 0, 0.88, "문서 A 갱신 본문", "doc_a.pdf")
    chunk_b = _make_chunk("doc-B", 1, 0.80, "문서 B 신규 본문", "doc_b.pdf")

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=[chunk_a_v1], query_embedding=[0.1]),
        HybridSearchResult(chunks=[chunk_a_v2, chunk_b], query_embedding=[0.2]),
        HybridSearchResult(chunks=[], query_embedding=[0.3]),
    ]

    llm_gateway, captured_cmds = _make_stream_gateway([["1차 답변"], ["2차 답변"], ["3차 답변"]])

    critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    critique_generator.generate.side_effect = [
        Critique.of(answered=False, missing=["세부 조건"], next_query="질의 2", confidence=0.4),
        Critique.of(answered=False, missing=["예외 사항"], next_query="질의 3", confidence=0.7),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.95),
    ]

    use_case = _make_use_case(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        critique_generator=critique_generator,
    )
    command = AgenticAskCommand(
        question="다회차 청크 누적 검증",
        budget=IterationBudget.of(max_iterations=4, token_budget=4000, timeout_ms=5000),
        confidence_threshold=0.9,
    )

    _ = [item async for item in use_case.execute(command)]

    assert len(captured_cmds) == 3
    assert critique_generator.generate.await_count == 3

    # 1회차: doc-A(0.75)
    iter1_chunks = critique_generator.generate.await_args_list[0].args[2]
    assert [(c.metadata.document_id, c.score) for c in iter1_chunks] == [("doc-A", 0.75)]
    assert "문서 A 1차 본문" in captured_cmds[0].messages[0].content

    # 2회차: doc-A(0.88) 갱신 + doc-B(0.80) 신규, 점수 내림차순
    iter2_chunks = critique_generator.generate.await_args_list[1].args[2]
    assert [(c.metadata.document_id, c.score) for c in iter2_chunks] == [
        ("doc-A", 0.88),
        ("doc-B", 0.80),
    ]
    iter2_system = captured_cmds[1].messages[0].content
    assert "문서 A 갱신 본문" in iter2_system
    assert "문서 B 신규 본문" in iter2_system
    assert iter2_system.index("문서 A 갱신 본문") < iter2_system.index("문서 B 신규 본문")

    # 3회차: chunks=[] 이어도 1·2회차 누적 청크가 그대로 유지되고, 이전 답변 누적 및 전체 비평 전달
    iter3_chunks = critique_generator.generate.await_args_list[2].args[2]
    assert [(c.metadata.document_id, c.score) for c in iter3_chunks] == [
        ("doc-A", 0.88),
        ("doc-B", 0.80),
    ]
    iter3_system = captured_cmds[2].messages[0].content
    assert "문서 A 갱신 본문" in iter3_system
    assert "문서 B 신규 본문" in iter3_system
    assert "1차 답변\n\n2차 답변" in iter3_system
    assert (
        critique_generator.generate.await_args_list[2].args[1]
        == "1차 답변\n\n2차 답변\n\n3차 답변"
    )


@pytest.mark.asyncio
async def test_multi_iteration_retains_higher_score_chunk_and_sorts_descending() -> None:
    chunk_a_high = _make_chunk("doc-A", 0, 0.90, "문서 A 고득점 본문", "doc_a.pdf")
    chunk_a_low = _make_chunk("doc-A", 0, 0.65, "문서 A 저득점 본문", "doc_a.pdf")
    chunk_b = _make_chunk("doc-B", 1, 0.85, "문서 B 본문", "doc_b.pdf")

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=[chunk_a_high], query_embedding=[0.1]),
        HybridSearchResult(chunks=[chunk_a_low, chunk_b], query_embedding=[0.2]),
    ]

    llm_gateway, captured_cmds = _make_stream_gateway([["1차 답변"], ["2차 답변"]])

    critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    critique_generator.generate.side_effect = [
        Critique.of(answered=False, missing=["추가 근거"], next_query="질의 2", confidence=0.5),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.92),
    ]

    use_case = _make_use_case(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        critique_generator=critique_generator,
    )
    command = AgenticAskCommand(
        question="낮은 점수 재검색 시 기존 청크 유지 검증",
        budget=IterationBudget.of(max_iterations=3, token_budget=2000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    _ = [item async for item in use_case.execute(command)]

    iter2_chunks = critique_generator.generate.await_args_list[1].args[2]
    assert [(c.metadata.document_id, c.score, c.text) for c in iter2_chunks] == [
        ("doc-A", 0.90, "문서 A 고득점 본문"),
        ("doc-B", 0.85, "문서 B 본문"),
    ]
    iter2_system = captured_cmds[1].messages[0].content
    assert "문서 A 고득점 본문" in iter2_system
    assert "문서 A 저득점 본문" not in iter2_system
    assert "문서 B 본문" in iter2_system


@pytest.mark.asyncio
async def test_second_iteration_injects_continuation_prompt_and_preserves_messages_structure() -> (
    None
):
    chunk_a = _make_chunk("doc-A", 0, 0.75, "환불 정책 기본 안내")
    chunk_b = _make_chunk("doc-B", 1, 0.85, "해지 위약금은 잔여 기간의 10%입니다.")

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=[chunk_a], query_embedding=[0.1]),
        HybridSearchResult(chunks=[chunk_b], query_embedding=[0.2]),
    ]

    llm_gateway, captured_cmds = _make_stream_gateway(
        [["1차 요약 답변"], ["해지 위약금은 잔여 기간의 10%입니다."]]
    )

    critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    critique_generator.generate.side_effect = [
        Critique.of(
            answered=False,
            missing=["해지 위약금"],
            next_query="해지 위약금 규정",
            confidence=0.5,
        ),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.95),
    ]

    use_case = _make_use_case(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        critique_generator=critique_generator,
    )
    history = [
        {"role": "user", "content": "프리미엄 요금제 알려줘"},
        {"role": "assistant", "content": "월 29,000원입니다."},
    ]
    command = AgenticAskCommand(
        question="환불 조건과 해지 위약금을 알려줘",
        budget=IterationBudget.of(max_iterations=3, token_budget=2000, timeout_ms=5000),
        confidence_threshold=0.8,
        conversation_history=history,
    )

    _ = [item async for item in use_case.execute(command)]

    assert len(captured_cmds) == 2

    # 1회차에는 보완 지시 블록 없음
    iter1_system = captured_cmds[0].messages[0].content
    assert "[이전 답변 보완 지시]" not in iter1_system
    assert iter1_system.endswith(RAG_SECURITY_POLICY_CLAUSE)

    # 2회차에는 보완 지시 블록·1차 답변·누락 항목이 RAG_SECURITY_POLICY_CLAUSE 앞에 삽입됨
    iter2_system = captured_cmds[1].messages[0].content
    assert "[이전 답변 보완 지시]" in iter2_system
    assert "1차 요약 답변" in iter2_system
    assert "해지 위약금" in iter2_system
    assert iter2_system.endswith(RAG_SECURITY_POLICY_CLAUSE)
    assert iter2_system.index("[이전 답변 보완 지시]") < iter2_system.index(
        RAG_SECURITY_POLICY_CLAUSE
    )

    # messages[1:]는 대화 이력 + 원문 질문 구조 그대로 유지
    for gw_cmd in captured_cmds:
        assert [(m.role, m.content) for m in gw_cmd.messages[1:]] == [
            ("user", "프리미엄 요금제 알려줘"),
            ("assistant", "월 29,000원입니다."),
            ("user", "환불 조건과 해지 위약금을 알려줘"),
        ]


@pytest.mark.asyncio
async def test_second_iteration_critique_receives_cumulative_answer_and_chunks() -> None:
    chunk_a = _make_chunk("doc-A", 0, 0.75, "문서 A 내용")
    chunk_b = _make_chunk("doc-B", 1, 0.85, "문서 B 내용")

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=[chunk_a], query_embedding=[0.1]),
        HybridSearchResult(chunks=[chunk_b], query_embedding=[0.2]),
    ]

    llm_gateway, _ = _make_stream_gateway([["1차 답변"], ["2차 보완"]])

    critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    critique_generator.generate.side_effect = [
        Critique.of(answered=False, missing=["추가 항목"], next_query="보완 검색", confidence=0.5),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.93),
    ]

    use_case = _make_use_case(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        critique_generator=critique_generator,
    )
    command = AgenticAskCommand(
        question="질문",
        budget=IterationBudget.of(max_iterations=3, token_budget=2000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    emitted = [item async for item in use_case.execute(command)]
    streamed_text = "".join(item for item in emitted if not item.startswith("__"))
    assert streamed_text == "1차 답변\n\n2차 보완"

    iter1_args = critique_generator.generate.await_args_list[0].args
    assert iter1_args[1] == "1차 답변"
    assert [(c.metadata.document_id, c.score) for c in iter1_args[2]] == [("doc-A", 0.75)]

    iter2_args = critique_generator.generate.await_args_list[1].args
    assert iter2_args[1] == "1차 답변\n\n2차 보완"
    assert [(c.metadata.document_id, c.score) for c in iter2_args[2]] == [
        ("doc-B", 0.85),
        ("doc-A", 0.75),
    ]


@pytest.mark.asyncio
async def test_lazy_separator_omits_leading_newlines_when_first_iteration_is_empty() -> None:
    chunk_a = _make_chunk("doc-A", 0, 0.80, "근거 본문")

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(chunks=[chunk_a], query_embedding=[0.1])

    llm_gateway, captured_cmds = _make_stream_gateway([[], ["보완 답변"]])

    critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    critique_generator.generate.side_effect = [
        Critique.of(answered=False, missing=["핵심 답변"], next_query="재검색", confidence=0.0),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.9),
    ]

    use_case = _make_use_case(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        critique_generator=critique_generator,
    )
    command = AgenticAskCommand(
        question="질문",
        budget=IterationBudget.of(max_iterations=3, token_budget=2000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    emitted = [item async for item in use_case.execute(command)]
    streamed_text = "".join(item for item in emitted if not item.startswith("__"))
    assert streamed_text == "보완 답변"
    assert not streamed_text.startswith("\n\n")

    # 1회차 출력이 비었으므로 2회차 프롬프트에 보완 지시가 들어가지 않음
    assert "[이전 답변 보완 지시]" not in captured_cmds[1].messages[0].content
    assert critique_generator.generate.await_args_list[0].args[1] == ""
    assert critique_generator.generate.await_args_list[1].args[1] == "보완 답변"


@pytest.mark.asyncio
async def test_lazy_separator_omits_trailing_newlines_when_second_iteration_is_empty() -> None:
    chunk_a = _make_chunk("doc-A", 0, 0.80, "근거 본문")

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(chunks=[chunk_a], query_embedding=[0.1])

    llm_gateway, _ = _make_stream_gateway([["1차 답변"], []])

    critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    critique_generator.generate.side_effect = [
        Critique.of(answered=False, missing=["추가 항목"], next_query="재검색", confidence=0.5),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.85),
    ]

    use_case = _make_use_case(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        critique_generator=critique_generator,
    )
    command = AgenticAskCommand(
        question="질문",
        budget=IterationBudget.of(max_iterations=3, token_budget=2000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    emitted = [item async for item in use_case.execute(command)]
    streamed_text = "".join(item for item in emitted if not item.startswith("__"))
    assert streamed_text == "1차 답변"
    assert not streamed_text.endswith("\n\n")
    assert critique_generator.generate.await_args_list[1].args[1] == "1차 답변"


@pytest.mark.asyncio
async def test_build_messages_truncates_previous_answer_at_max_chars() -> None:
    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    llm_gateway = MagicMock(spec=LlmGatewayService)
    critique_generator = AsyncMock(spec=CritiqueGeneratorService)

    use_case = _make_use_case(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        critique_generator=critique_generator,
    )

    long_previous = "가" * (MAX_PREVIOUS_ANSWER_CHARS + 500)
    messages = await use_case._build_messages(
        question="질문",
        chunks=[_make_chunk("doc-A", 0, 0.9, "근거")],
        user_id="user-1",
        history=None,
        previous_answer=long_previous,
        missing_items=["누락 A"],
    )

    system_content = messages[0].content
    expected_truncated = "가" * (MAX_PREVIOUS_ANSWER_CHARS - 3) + "..."
    assert "[이전 답변 보완 지시]" in system_content
    assert expected_truncated in system_content
    assert long_previous not in system_content
    assert "가" * MAX_PREVIOUS_ANSWER_CHARS not in system_content
    assert "누락 A" in system_content
    assert system_content.endswith(RAG_SECURITY_POLICY_CLAUSE)

    # 공백만 있는 previous_answer는 보완 지시를 삽입하지 않음
    whitespace_messages = await use_case._build_messages(
        question="질문",
        chunks=[_make_chunk("doc-A", 0, 0.9, "근거")],
        user_id="user-1",
        history=None,
        previous_answer="   \n  ",
        missing_items=["누락 A"],
    )
    assert "[이전 답변 보완 지시]" not in whitespace_messages[0].content


@pytest.mark.asyncio
async def test_pii_is_masked_consistently_in_stream_critique_and_second_iteration_prompt() -> None:
    chunk_a = _make_chunk("doc-A", 0, 0.80, "고객센터 안내 문서")

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(chunks=[chunk_a], query_embedding=[0.1])

    llm_gateway, captured_cmds = _make_stream_gateway(
        [["담당자 연락처는 010-1234-5678 입니다."], ["운영 시간은 평일 9시~18시입니다."]]
    )

    critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    critique_generator.generate.side_effect = [
        Critique.of(answered=False, missing=["운영 시간"], next_query="운영 시간", confidence=0.5),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.95),
    ]

    use_case = _make_use_case(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        critique_generator=critique_generator,
    )
    command = AgenticAskCommand(
        question="고객센터 연락처와 운영 시간",
        budget=IterationBudget.of(max_iterations=3, token_budget=2000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    emitted = [item async for item in use_case.execute(command)]
    streamed_text = "".join(item for item in emitted if not item.startswith("__"))

    expected_iter1_masked = "담당자 연락처는 [REDACTED_KR_PHONE] 입니다."
    expected_full_masked = f"{expected_iter1_masked}\n\n운영 시간은 평일 9시~18시입니다."

    assert streamed_text == expected_full_masked
    assert "010-1234-5678" not in streamed_text

    # 1회차 비평에 마스킹된 텍스트 전달
    iter1_critique_answer = critique_generator.generate.await_args_list[0].args[1]
    assert iter1_critique_answer == expected_iter1_masked
    assert "010-1234-5678" not in iter1_critique_answer

    # 2회차 프롬프트의 이전 답변에 마스킹된 텍스트 전달
    iter2_system = captured_cmds[1].messages[0].content
    assert expected_iter1_masked in iter2_system
    assert "010-1234-5678" not in iter2_system

    # 2회차 비평에 마스킹된 전체 누적 답변 전달
    iter2_critique_answer = critique_generator.generate.await_args_list[1].args[1]
    assert iter2_critique_answer == expected_full_masked
    assert "010-1234-5678" not in iter2_critique_answer


@pytest.mark.asyncio
async def test_single_iteration_satisfied_keeps_prompt_and_progress_sequence_unchanged() -> None:
    chunk_a = _make_chunk("doc-A", 0, 0.92, "환불 기한은 7일 이내입니다.")

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(chunks=[chunk_a], query_embedding=[0.1])

    llm_gateway, captured_cmds = _make_stream_gateway([["환불 기한은 7일 이내입니다."]])

    critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.95
    )

    events: list[dict] = []

    async def on_progress(payload: dict) -> None:
        events.append(payload)

    use_case = _make_use_case(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        critique_generator=critique_generator,
        on_progress=on_progress,
    )
    command = AgenticAskCommand(
        question="환불 기한은?",
        budget=IterationBudget.of(max_iterations=3, token_budget=2000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    emitted = [item async for item in use_case.execute(command)]
    streamed_text = "".join(item for item in emitted if not item.startswith("__"))
    assert streamed_text == "환불 기한은 7일 이내입니다."
    assert "[이전 답변 보완 지시]" not in captured_cmds[0].messages[0].content
    assert [e["phase"] for e in events] == ["searching", "generating", "critiquing", "critiquing"]
    assert events[-1] == {"iteration": 1, "phase": "critiquing", "confidence": 0.95, "missing": []}
