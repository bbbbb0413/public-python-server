"""SPEC-140 QA 수용 기준 검증 테스트:
단순 RAG 응답·시맨틱 캐시 장애 Fail-Open 격리, 비평 진입 취소 검사,
시맨틱 인덱스 스키마 검증 및 RediSearch 태그 이스케이프 보강.
"""

import asyncio
import json
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest
from redis.asyncio import Redis
from redis.exceptions import ResponseError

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
from ai_service.rag.infrastructure.cache.redis_semantic_cache_adapter import (
    INDEX_ALREADY_EXISTS_MESSAGE,
    INDEX_NAME,
    RedisSemanticCacheAdapter,
    SemanticCacheHit,
    _escape_tag_value,
)
from ai_service.rag.infrastructure.messaging.ask_requested_consumer import (
    AskRequestedConsumer,
)
from ai_service.rag.rag_composition import RagComposition
from ai_service.rag.repository import ConversationSessionRepository
from ai_service.rag.schemas import (
    ConversationSession,
    Critique,
    GuardrailVerdict,
    IterationBudget,
)


def _make_settings(*, semantic_cache_enabled: bool = True) -> Settings:
    return Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=semantic_cache_enabled,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )


def _make_chunk(
    document_id: str = "doc-spec140-1",
    chunk_index: int = 0,
    text: str = "서비스 환불은 결제일 기준 7일 이내 신청 가능합니다.",
) -> SimilaritySearchResult:
    return SimilaritySearchResult(
        text=text,
        score=0.93,
        metadata=VectorDocumentMetadata(
            document_id=document_id,
            file_name="policy.pdf",
            chunk_index=chunk_index,
        ),
    )


def _make_ask_use_case(
    *,
    llm_tokens: list[str] | None = None,
    chunks: list[SimilaritySearchResult] | None = None,
    llm_cache: AsyncMock | None = None,
    semantic_cache: AsyncMock | RedisSemanticCacheAdapter | None = None,
    critique_confidence: float = 0.92,
    critique_generator: AsyncMock | None = None,
    semantic_cache_enabled: bool = True,
) -> tuple[
    AskUseCase,
    MagicMock,
    AsyncMock,
    AsyncMock | RedisSemanticCacheAdapter,
    AsyncMock,
]:
    tokens = llm_tokens if llm_tokens is not None else ["환불은 ", "7일 이내 ", "가능합니다."]
    resolved_chunks = chunks if chunks is not None else [_make_chunk()]

    llm_gateway = MagicMock(spec=LlmGatewayService)

    def _stream(_command: object) -> AsyncIterator[str]:
        async def _gen() -> AsyncIterator[str]:
            for tok in tokens:
                yield tok

        return _gen()

    llm_gateway.stream.side_effect = _stream

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(
        chunks=resolved_chunks,
        query_embedding=[0.25, 0.75],
    )

    prompt_service = AsyncMock(spec=PromptService)
    prompt_service.execute.return_value = PromptTemplate.create(
        "rag-qa-system",
        "Context: {{context}}\nDate: {{currentDate}}",
        ["context", "currentDate"],
    )

    resolved_llm_cache = llm_cache or AsyncMock()
    if llm_cache is None:
        resolved_llm_cache.get.return_value = None

    resolved_semantic_cache: AsyncMock | RedisSemanticCacheAdapter
    if semantic_cache is None:
        sem_mock = AsyncMock()
        sem_mock.find_similar.return_value = None
        resolved_semantic_cache = sem_mock
    else:
        resolved_semantic_cache = semantic_cache

    session_repo = AsyncMock(spec=ConversationSessionRepository)
    session_repo.find_by_id.return_value = None

    query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    query_rewriter.is_follow_up.return_value = False

    resolved_critique = critique_generator or AsyncMock(spec=CritiqueGeneratorService)
    if critique_generator is None:
        resolved_critique.generate.return_value = Critique.of(
            answered=True,
            missing=[],
            next_query="",
            confidence=critique_confidence,
        )

    use_case = AskUseCase(
        llm_gateway=llm_gateway,
        hybrid_search=hybrid_search,
        get_active_prompt=prompt_service,
        llm_cache=resolved_llm_cache,
        semantic_cache=resolved_semantic_cache,
        settings=_make_settings(semantic_cache_enabled=semantic_cache_enabled),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo,
        query_rewriter=query_rewriter,
        critique_generator=resolved_critique,
    )
    return use_case, llm_gateway, resolved_llm_cache, resolved_semantic_cache, resolved_critique


def _assert_no_sensitive_text_in_warnings(
    records: list[object],
    *,
    question: str,
    answer: str,
) -> None:
    for record in records:
        msg = record.getMessage()  # type: ignore[attr-defined]
        assert question not in msg
        assert answer not in msg


# ---------------------------------------------------------------------------
# AC-1: llm_cache.get ConnectionError -> Fail-Open 폴백
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac1_llm_cache_get_connection_error_falls_back_to_llm_without_leaking_payload(
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm_cache = AsyncMock()
    llm_cache.get.side_effect = ConnectionError("redis db 2 connection refused")

    use_case, llm_gateway, _, semantic_cache, critique = _make_ask_use_case(
        llm_cache=llm_cache,
        critique_confidence=0.91,
    )
    assert isinstance(semantic_cache, AsyncMock)

    sensitive_question = "민감한-환불-질문-SECRET-9981"
    with caplog.at_level("WARNING"):
        events = [
            item
            async for item in use_case.execute(
                AskCommand(question=sensitive_question, tenant="tenant-a", user_id="user-1")
            )
        ]

    answer = "".join(e for e in events if not e.startswith("__"))
    confidence_events = [e for e in events if e.startswith("__CONFIDENCE:")]

    assert answer == "환불은 7일 이내 가능합니다."
    assert len(confidence_events) == 1
    assert json.loads(confidence_events[0].removeprefix("__CONFIDENCE:"))["confidence"] == 0.91
    semantic_cache.find_similar.assert_awaited_once()
    llm_gateway.stream.assert_called_once()
    llm_cache.set_with_ttl.assert_awaited_once()
    semantic_cache.store.assert_awaited_once()
    critique.generate.assert_awaited_once()

    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert warnings[0].exc_info is not None
    _assert_no_sensitive_text_in_warnings(warnings, question=sensitive_question, answer=answer)


@pytest.mark.asyncio
async def test_ac1_llm_cache_get_connection_error_falls_back_to_semantic_hit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm_cache = AsyncMock()
    llm_cache.get.side_effect = ConnectionError("redis db 2 timeout")
    semantic_cache = AsyncMock()
    semantic_cache.find_similar.return_value = SemanticCacheHit(
        answer="시맨틱 캐시에서 복구된 답변",
        score=0.96,
    )

    use_case, llm_gateway, _, _, critique = _make_ask_use_case(
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        critique_confidence=0.88,
    )

    sensitive_question = "비밀-질문-SEMANTIC-HIT-101"
    with caplog.at_level("WARNING"):
        events = [item async for item in use_case.execute(AskCommand(question=sensitive_question))]

    answer = "".join(e for e in events if not e.startswith("__"))
    confidence_events = [e for e in events if e.startswith("__CONFIDENCE:")]

    assert answer == "시맨틱 캐시에서 복구된 답변"
    assert len(confidence_events) == 1
    assert json.loads(confidence_events[0].removeprefix("__CONFIDENCE:"))["confidence"] == 0.88
    llm_gateway.stream.assert_not_called()
    critique.generate.assert_awaited_once()

    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert warnings[0].exc_info is not None
    _assert_no_sensitive_text_in_warnings(warnings, question=sensitive_question, answer=answer)


# ---------------------------------------------------------------------------
# AC-2: semantic_cache.find_similar RediSearch ResponseError -> Fail-Open 폴백
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac2_semantic_cache_find_similar_response_error_falls_back_to_llm(
    caplog: pytest.LogCaptureFixture,
) -> None:
    semantic_cache = AsyncMock()
    semantic_cache.find_similar.side_effect = ResponseError(
        "Syntax error at offset 12 near tenant"
    )

    use_case, llm_gateway, llm_cache, _, critique = _make_ask_use_case(
        semantic_cache=semantic_cache,
        critique_confidence=0.89,
    )

    sensitive_question = "단일-턴-민감-질문-RESPERR-42"
    with caplog.at_level("WARNING"):
        events = [item async for item in use_case.execute(AskCommand(question=sensitive_question))]

    answer = "".join(e for e in events if not e.startswith("__"))
    confidence_events = [e for e in events if e.startswith("__CONFIDENCE:")]

    assert answer == "환불은 7일 이내 가능합니다."
    assert len(confidence_events) == 1
    assert json.loads(confidence_events[0].removeprefix("__CONFIDENCE:"))["confidence"] == 0.89
    llm_gateway.stream.assert_called_once()
    llm_cache.set_with_ttl.assert_awaited_once()
    semantic_cache.store.assert_awaited_once()
    critique.generate.assert_awaited_once()

    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert warnings[0].exc_info is not None
    _assert_no_sensitive_text_in_warnings(warnings, question=sensitive_question, answer=answer)


# ---------------------------------------------------------------------------
# AC-3: 캐시 저장 실패 격리 (단독·동시·전면 장애)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac3_llm_cache_set_timeout_does_not_block_semantic_store_or_critique(
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm_cache = AsyncMock()
    llm_cache.get.return_value = None
    llm_cache.set_with_ttl.side_effect = TimeoutError("redis set_with_ttl timed out")

    use_case, _, _, semantic_cache, critique = _make_ask_use_case(
        llm_cache=llm_cache,
        critique_confidence=0.9,
    )
    assert isinstance(semantic_cache, AsyncMock)

    sensitive_question = "저장-타임아웃-민감-질문-777"
    with caplog.at_level("WARNING"):
        events = [item async for item in use_case.execute(AskCommand(question=sensitive_question))]

    answer = "".join(e for e in events if not e.startswith("__"))
    confidence_events = [e for e in events if e.startswith("__CONFIDENCE:")]

    assert answer == "환불은 7일 이내 가능합니다."
    assert len(confidence_events) == 1
    assert json.loads(confidence_events[0].removeprefix("__CONFIDENCE:"))["confidence"] == 0.9
    semantic_cache.store.assert_awaited_once()
    critique.generate.assert_awaited_once()

    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert warnings[0].exc_info is not None
    _assert_no_sensitive_text_in_warnings(warnings, question=sensitive_question, answer=answer)


@pytest.mark.asyncio
async def test_ac3_both_cache_writes_failing_still_emits_answer_and_confidence(
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm_cache = AsyncMock()
    llm_cache.get.return_value = None
    llm_cache.set_with_ttl.side_effect = TimeoutError("llm cache write timeout")

    semantic_cache = AsyncMock()
    semantic_cache.find_similar.return_value = None
    semantic_cache.store.side_effect = ConnectionError("semantic cache write connection reset")

    use_case, _, _, _, critique = _make_ask_use_case(
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        critique_confidence=0.84,
    )

    sensitive_question = "양쪽-저장-실패-민감-질문-888"
    with caplog.at_level("WARNING"):
        events = [item async for item in use_case.execute(AskCommand(question=sensitive_question))]

    answer = "".join(e for e in events if not e.startswith("__"))
    confidence_events = [e for e in events if e.startswith("__CONFIDENCE:")]

    assert answer == "환불은 7일 이내 가능합니다."
    assert len(confidence_events) == 1
    assert json.loads(confidence_events[0].removeprefix("__CONFIDENCE:"))["confidence"] == 0.84
    llm_cache.set_with_ttl.assert_awaited_once()
    semantic_cache.store.assert_awaited_once()
    critique.generate.assert_awaited_once()

    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 2
    assert all(w.exc_info is not None for w in warnings)
    _assert_no_sensitive_text_in_warnings(warnings, question=sensitive_question, answer=answer)


@pytest.mark.asyncio
async def test_ac3_total_redis_outage_across_all_four_cache_calls_succeeds(
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm_cache = AsyncMock()
    llm_cache.get.side_effect = ConnectionError("redis down on get")
    llm_cache.set_with_ttl.side_effect = TimeoutError("redis down on set")

    semantic_cache = AsyncMock()
    semantic_cache.find_similar.side_effect = ResponseError("redis down on find")
    semantic_cache.store.side_effect = ConnectionError("redis down on store")

    use_case, llm_gateway, _, _, critique = _make_ask_use_case(
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        critique_confidence=0.95,
    )

    sensitive_question = "전면-장애-민감-질문-555"
    with caplog.at_level("WARNING"):
        events = [item async for item in use_case.execute(AskCommand(question=sensitive_question))]

    answer = "".join(e for e in events if not e.startswith("__"))
    confidence_events = [e for e in events if e.startswith("__CONFIDENCE:")]

    assert answer == "환불은 7일 이내 가능합니다."
    assert len(confidence_events) == 1
    assert json.loads(confidence_events[0].removeprefix("__CONFIDENCE:"))["confidence"] == 0.95
    llm_gateway.stream.assert_called_once()
    critique.generate.assert_awaited_once()

    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 4
    assert all(w.exc_info is not None for w in warnings)
    _assert_no_sensitive_text_in_warnings(warnings, question=sensitive_question, answer=answer)


# ---------------------------------------------------------------------------
# AC-4: asyncio.CancelledError 비삼킴 전파
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage",
    ["llm_get", "semantic_find", "llm_set", "semantic_store"],
)
async def test_ac4_cancelled_error_propagates_without_warning_from_every_cache_stage(
    stage: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm_cache = AsyncMock()
    llm_cache.get.return_value = None
    semantic_cache = AsyncMock()
    semantic_cache.find_similar.return_value = None

    if stage == "llm_get":
        llm_cache.get.side_effect = asyncio.CancelledError()
    elif stage == "semantic_find":
        semantic_cache.find_similar.side_effect = asyncio.CancelledError()
    elif stage == "llm_set":
        llm_cache.set_with_ttl.side_effect = asyncio.CancelledError()
    elif stage == "semantic_store":
        semantic_cache.store.side_effect = asyncio.CancelledError()

    use_case, _, _, _, critique = _make_ask_use_case(
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
    )

    with caplog.at_level("WARNING"), pytest.raises(asyncio.CancelledError):
        _ = [item async for item in use_case.execute(AskCommand(question="취소 전파 확인"))]

    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    critique.generate.assert_not_called()


# ---------------------------------------------------------------------------
# AC-5: 비캐시 경로 캐시 저장 도중·직후 취소 시 비평 미호출
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cancel_phase",
    ["llm_set", "semantic_store", "llm_set_timeout_then_cancel"],
)
async def test_ac5_cancelled_during_cache_write_skips_critique_and_confidence(
    cancel_phase: str,
) -> None:
    cancelled = False

    async def _is_cancelled() -> bool:
        return cancelled

    llm_cache = AsyncMock()
    llm_cache.get.return_value = None
    semantic_cache = AsyncMock()
    semantic_cache.find_similar.return_value = None

    if cancel_phase == "llm_set":

        async def _cancel_on_llm_set(_key: str, _val: str, _ttl: int) -> None:
            nonlocal cancelled
            cancelled = True

        llm_cache.set_with_ttl.side_effect = _cancel_on_llm_set
    elif cancel_phase == "semantic_store":

        async def _cancel_on_semantic_store(
            _emb: list[float], _q: str, _a: str, _ttl: int, _scope: str
        ) -> None:
            nonlocal cancelled
            cancelled = True

        semantic_cache.store.side_effect = _cancel_on_semantic_store
    elif cancel_phase == "llm_set_timeout_then_cancel":

        async def _timeout_and_cancel(_key: str, _val: str, _ttl: int) -> None:
            nonlocal cancelled
            cancelled = True
            raise TimeoutError("redis timeout while user cancelled")

        llm_cache.set_with_ttl.side_effect = _timeout_and_cancel

    use_case, _, _, _, critique = _make_ask_use_case(
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
    )

    events = [
        item
        async for item in use_case.execute(
            AskCommand(question="캐시 저장 중 취소", is_cancelled=_is_cancelled)
        )
    ]

    answer = "".join(e for e in events if not e.startswith("__"))
    assert answer == "환불은 7일 이내 가능합니다."
    assert not any(e.startswith("__CONFIDENCE:") for e in events)
    critique.generate.assert_not_called()


# ---------------------------------------------------------------------------
# AC-6: ensure_index 구 스키마 / 타입 불일치 / FT.INFO 실패 -> 비활성 유지
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "incompatible_info",
    [
        # tenant 필드 누락 (SPEC-138 이전 구 스키마)
        [
            b"index_name",
            b"sem_cache_idx",
            b"num_docs",
            42,
            b"attributes",
            [
                [
                    b"identifier",
                    b"embedding",
                    b"attribute",
                    b"embedding",
                    b"type",
                    b"VECTOR",
                    b"DIM",
                    1536,
                ],
            ],
        ],
        # tenant 타입이 TAG가 아님 (TEXT)
        {
            b"index_name": b"sem_cache_idx",
            b"attributes": [
                {b"identifier": b"embedding", b"attribute": b"embedding", b"type": b"VECTOR"},
                {b"identifier": b"tenant", b"attribute": b"tenant", b"type": b"TEXT"},
            ],
        },
        # embedding 타입이 VECTOR가 아님 (TEXT)
        {
            "index_name": "sem_cache_idx",
            "attributes": [
                {"identifier": "embedding", "attribute": "embedding", "type": "TEXT"},
                {"identifier": "tenant", "attribute": "tenant", "type": "TAG"},
            ],
        },
        # attributes 값이 비정상 타입
        {"index_name": "sem_cache_idx", "attributes": "invalid"},
        # 홀수 길이 평면 리스트
        [b"attributes"],
    ],
)
async def test_ac6_ensure_index_disables_adapter_without_dropindex_on_incompatible_schema(
    incompatible_info: object,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mock_redis = AsyncMock()
    mock_redis.execute_command.side_effect = [
        ResponseError(INDEX_ALREADY_EXISTS_MESSAGE),
        incompatible_info,
    ]
    adapter = RedisSemanticCacheAdapter(mock_redis, embedding_dimension=2)
    # 이미 True였던 상태라도 재검증 실패 시 False로 내려가야 함
    adapter._index_ready = True

    with caplog.at_level("WARNING"):
        await adapter.ensure_index()

    assert adapter._index_ready is False
    assert any(r.levelname == "WARNING" for r in caplog.records)

    executed_cmds = [call.args[0] for call in mock_redis.execute_command.await_args_list]
    assert executed_cmds == ["FT.CREATE", "FT.INFO"]
    assert "FT.DROPINDEX" not in executed_cmds

    # 후속 find_similar 및 store는 Redis 호출 없이 no-op
    hit = await adapter.find_similar([0.5, 0.5], 0.85, "default_0123456789abcdef01234567")
    assert hit is None
    await adapter.store([0.5, 0.5], "질문", "답변", 60, "default_0123456789abcdef01234567")

    assert mock_redis.execute_command.await_count == 2
    mock_redis.hset.assert_not_called()
    mock_redis.expire.assert_not_called()


@pytest.mark.asyncio
async def test_ac6_ensure_index_handles_ft_info_response_error_and_rethrows_non_exists_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mock_redis = AsyncMock()
    mock_redis.execute_command.side_effect = [
        ResponseError(INDEX_ALREADY_EXISTS_MESSAGE),
        ResponseError("ERR FT.INFO unavailable"),
    ]
    adapter = RedisSemanticCacheAdapter(mock_redis, embedding_dimension=2)
    adapter._index_ready = True

    with caplog.at_level("WARNING"):
        await adapter.ensure_index()

    assert adapter._index_ready is False
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert warnings[0].exc_info is not None

    # RediSearch 미지원 등 타 FT.CREATE 예외는 기존처럼 재전파 + _index_ready=False
    mock_redis_no_module = AsyncMock()
    mock_redis_no_module.execute_command.side_effect = ResponseError(
        "unknown command 'FT.CREATE'"
    )
    adapter_no_module = RedisSemanticCacheAdapter(mock_redis_no_module, embedding_dimension=2)
    adapter_no_module._index_ready = True

    with pytest.raises(ResponseError, match="unknown command 'FT.CREATE'"):
        await adapter_no_module.ensure_index()

    assert adapter_no_module._index_ready is False


# ---------------------------------------------------------------------------
# AC-7: ensure_index 호환 기존 인덱스 (RESP2 / RESP3) -> 활성화 및 정상 동작
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "compatible_info",
    [
        # RESP2 bytes 평면 리스트 (숫자/CASESENSITIVE flag 포함)
        [
            b"index_name",
            b"sem_cache_idx",
            b"num_docs",
            10,
            b"attributes",
            [
                [
                    b"identifier",
                    b"embedding",
                    b"attribute",
                    b"embedding",
                    b"type",
                    b"VECTOR",
                    b"DIM",
                    2,
                ],
                [
                    b"identifier",
                    b"tenant",
                    b"attribute",
                    b"tenant",
                    b"type",
                    b"TAG",
                    b"SEPARATOR",
                    b",",
                    b"CASESENSITIVE",
                ],
            ],
        ],
        # RESP2 str 평면 리스트 (대소문자 혼용)
        [
            "INDEX_NAME",
            "sem_cache_idx",
            "ATTRIBUTES",
            [
                ["IDENTIFIER", "Embedding", "TYPE", "vector"],
                ["ATTRIBUTE", "Tenant", "TYPE", "tag"],
            ],
        ],
        # RESP3 dict (bytes)
        {
            b"index_name": b"sem_cache_idx",
            b"attributes": [
                {b"identifier": b"embedding", b"attribute": b"embedding", b"type": b"VECTOR"},
                {b"identifier": b"tenant", b"attribute": b"tenant", b"type": b"TAG"},
            ],
        },
        # RESP3 dict (str, 대소문자 혼용)
        {
            "index_name": "sem_cache_idx",
            "Attributes": [
                {"Identifier": "EMBEDDING", "Type": "Vector"},
                {"Attribute": "TENANT", "Type": "Tag"},
            ],
        },
    ],
)
async def test_ac7_ensure_index_enables_adapter_for_compatible_resp2_and_resp3_info(
    compatible_info: object,
) -> None:
    mock_redis = AsyncMock()
    mock_redis.execute_command.side_effect = [
        ResponseError(INDEX_ALREADY_EXISTS_MESSAGE),
        compatible_info,
        [
            1,
            b"sem:cache:doc-1",
            [b"answer", "호환 스키마 응답".encode(), b"dist", b"0.04"],
        ],
    ]
    adapter = RedisSemanticCacheAdapter(mock_redis, embedding_dimension=2)

    await adapter.ensure_index()

    assert adapter._index_ready is True
    assert mock_redis.execute_command.await_args_list[1].args == ("FT.INFO", INDEX_NAME)

    hit = await adapter.find_similar([0.5, 0.5], 0.85, "default_0123456789abcdef01234567")
    assert hit is not None
    assert hit.answer == "호환 스키마 응답"
    assert hit.score == pytest.approx(0.96)

    await adapter.store(
        [0.5, 0.5], "질문", "호환 스키마 응답", 120, "default_0123456789abcdef01234567"
    )
    mock_redis.hset.assert_awaited_once()
    mock_redis.expire.assert_awaited_once()


# ---------------------------------------------------------------------------
# AC-8: _escape_tag_value 및 find_similar 슬래시·역슬래시·빈문자열·특수문자
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (r"org/team\1_abcdef0123456789abcdef01", r"org\/team\\1_abcdef0123456789abcdef01"),
        ("", ""),
        (r"a\/b\\c//d", r"a\\\/b\\\\c\/\/d"),
        ("plain_tenant_123", "plain_tenant_123"),
    ],
)
def test_ac8_escape_tag_value_handles_slash_backslash_and_empty_single_pass(
    raw_value: str, expected: str
) -> None:
    assert _escape_tag_value(raw_value) == expected


def test_ac8_escape_tag_value_preserves_all_redisearch_special_characters() -> None:
    specials = ",.<>{}[]\"':;!@#$%^&*()-+=~|/\\ "
    escaped = _escape_tag_value(specials)
    expected = "".join(f"\\{ch}" for ch in specials)
    assert escaped == expected


@pytest.mark.asyncio
async def test_ac8_store_preserves_raw_tenant_and_find_similar_escapes_in_ft_search() -> None:
    raw_tenant = r"org/team\1_abcdef0123456789abcdef01"
    expected_escaped = r"org\/team\\1_abcdef0123456789abcdef01"

    mock_redis = AsyncMock()
    mock_redis.execute_command.return_value = [
        1,
        b"sem:cache:1",
        [b"answer", "이스케이프 조회 성공".encode(), b"dist", b"0.05"],
    ]
    adapter = RedisSemanticCacheAdapter(mock_redis, embedding_dimension=2)
    adapter._index_ready = True

    await adapter.store([0.5, 0.5], "질문", "이스케이프 조회 성공", 60, raw_tenant)
    _, hset_kwargs = mock_redis.hset.await_args
    assert hset_kwargs["mapping"]["tenant"] == raw_tenant

    hit = await adapter.find_similar([0.5, 0.5], 0.85, raw_tenant)
    assert hit is not None
    assert hit.answer == "이스케이프 조회 성공"
    search_args = mock_redis.execute_command.await_args.args
    assert search_args[0] == "FT.SEARCH"
    assert search_args[1] == INDEX_NAME
    assert search_args[2] == f"(@tenant:{{{expected_escaped}}})=>[KNN 1 @embedding $vec AS dist]"


# ---------------------------------------------------------------------------
# 계층 맞물림: AskRequestedConsumer + AskUseCase + RedisSemanticCacheAdapter
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_consumer_completes_session_and_done_without_error_on_total_cache_failure() -> None:
    """실제 AskUseCase가 캐시 조회·저장 전면 장애를 Fail-Open 격리하면
    AskRequestedConsumer가 publish_error 없이 토큰·세션·done 이벤트를 정상 완료한다.
    """
    llm_cache = AsyncMock()
    llm_cache.get.side_effect = ConnectionError("redis cache read failed")
    llm_cache.set_with_ttl.side_effect = TimeoutError("redis cache write timed out")

    semantic_cache = AsyncMock()
    semantic_cache.find_similar.side_effect = ResponseError("FT.SEARCH failed")
    semantic_cache.store.side_effect = ConnectionError("semantic cache write failed")

    use_case, _, _, _, _ = _make_ask_use_case(
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        critique_confidence=0.93,
    )

    session = ConversationSession.create("user-1", "환불 문의")
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=session)
    session_repo.persist = AsyncMock(return_value=session)
    session_repo.update = AsyncMock(return_value=session)

    router = MagicMock(spec=QueryComplexityRouter)
    router.route.return_value = "simple"

    validator = MagicMock(spec=RagContentValidator)
    validator.inspect_input.return_value = GuardrailVerdict.allow()

    composition = RagComposition(
        ask_use_case=use_case,
        agentic_ask_use_case=MagicMock(spec=AgenticAskUseCase),
        query_complexity_router=router,
        rag_validator=validator,
        secret_pii_scanner=SecretPiiScanner(),
        get_session_use_case=MagicMock(spec=GetSessionUseCase),
        get_sessions_use_case=MagicMock(spec=GetSessionsUseCase),
        delete_session_use_case=MagicMock(),
        session_repo=session_repo,
        budget=IterationBudget.of(3, 10000, 10000),
        confidence_threshold=0.8,
        hyde_max_query_words=5,
        guardrail_enabled=False,
    )

    publisher = AsyncMock()
    redis_client = MagicMock(spec=Redis)
    redis_client.get = AsyncMock(return_value=None)

    consumer = AskRequestedConsumer(
        brokers="localhost:9092",
        redis_client=redis_client,
        composition=composition,
    )
    consumer._publisher = publisher

    payload = json.dumps(
        {
            "jobId": "job-spec140-1",
            "question": "환불 기간이 어떻게 되나요?",
            "userId": "user-1",
            "sessionId": session.get_session_id(),
        }
    ).encode("utf-8")

    await consumer._handle_record(payload)

    publisher.publish_error.assert_not_called()
    publisher.publish_sources.assert_awaited_once()
    emitted_tokens = "".join(call.args[1] for call in publisher.publish_token.await_args_list)
    assert emitted_tokens == "환불은 7일 이내 가능합니다."
    publisher.publish_done.assert_awaited_once()
    session_repo.update.assert_awaited_once()
    saved_session = session_repo.update.await_args.args[0]
    last_turn = saved_session.turns[-1]
    assert last_turn.content == "환불은 7일 이내 가능합니다."
    assert last_turn.confidence == pytest.approx(0.93)


@pytest.mark.asyncio
async def test_ask_use_case_works_cleanly_with_disabled_legacy_semantic_cache_adapter() -> None:
    """구 스키마로 인해 ensure_index가 비활성화한 실제 RedisSemanticCacheAdapter와
    AskUseCase가 연동될 때 FT.SEARCH 호출 없이 정상 LLM 답변·__CONFIDENCE를 완료한다.
    """
    mock_redis = AsyncMock()
    mock_redis.execute_command.side_effect = [
        ResponseError(INDEX_ALREADY_EXISTS_MESSAGE),
        [
            b"index_name",
            b"sem_cache_idx",
            b"attributes",
            [[b"identifier", b"embedding", b"attribute", b"embedding", b"type", b"VECTOR"]],
        ],
    ]
    real_semantic_adapter = RedisSemanticCacheAdapter(mock_redis, embedding_dimension=2)
    await real_semantic_adapter.ensure_index()
    assert real_semantic_adapter._index_ready is False

    use_case, llm_gateway, llm_cache, _, critique = _make_ask_use_case(
        semantic_cache=real_semantic_adapter,
        critique_confidence=0.94,
    )

    events = [
        item
        async for item in use_case.execute(
            AskCommand(question="구 스키마 환경 질의", tenant=r"org/team\1")
        )
    ]

    answer = "".join(e for e in events if not e.startswith("__"))
    confidence_events = [e for e in events if e.startswith("__CONFIDENCE:")]

    assert answer == "환불은 7일 이내 가능합니다."
    assert len(confidence_events) == 1
    assert json.loads(confidence_events[0].removeprefix("__CONFIDENCE:"))["confidence"] == 0.94
    llm_gateway.stream.assert_called_once()
    llm_cache.set_with_ttl.assert_awaited_once()
    critique.generate.assert_awaited_once()
    # ensure_index의 FT.CREATE + FT.INFO 2회 외에 FT.SEARCH/hset 호출 없음
    assert mock_redis.execute_command.await_count == 2
    mock_redis.hset.assert_not_called()
