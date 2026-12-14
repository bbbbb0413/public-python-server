import asyncio
import logging
import warnings
from collections.abc import AsyncIterator
from contextlib import ExitStack
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from motor.motor_asyncio import AsyncIOMotorDatabase
from redis.asyncio import Redis

from ai_service.core.config import Settings
from ai_service.knowledge.repository import QdrantVectorAdapter
from ai_service.knowledge.schemas import SimilaritySearchResult, VectorDocumentMetadata
from ai_service.llm_gateway.application.cost_tracking_service import CostTrackingService
from ai_service.llm_gateway.application.fallback_service import (
    AllFallbacksFailedError,
    FallbackService,
)
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.application.llm_routing_service import LlmRoutingService
from ai_service.llm_gateway.schemas import GatewayCallCommand
from ai_service.prompt.schemas import PromptTemplate
from ai_service.prompt.service import PromptService
from ai_service.rag.application.ask_command import AskCommand
from ai_service.rag.application.ask_use_case import AskUseCase
from ai_service.rag.application.command.hybrid_search_command import HybridSearchCommand
from ai_service.rag.application.conversational_query_rewriter_service import (
    QUERY_REWRITE_FEATURE,
    ConversationalQueryRewriter,
)
from ai_service.rag.application.filter.rag_content_validator import RagContentValidator
from ai_service.rag.application.filter.secret_pii_scanner import SecretPiiScanner
from ai_service.rag.application.hybrid_search_use_case import (
    HybridSearchResult,
    HybridSearchUseCase,
)
from ai_service.rag.application.hyde_service import HYDE_FEATURE, HydeService
from ai_service.rag.application.query_decomposer_service import (
    QUERY_DECOMPOSE_FEATURE,
    QueryDecomposer,
)
from ai_service.rag.application.rrf_fusion_service import RrfFusionService
from ai_service.rag.infrastructure.search.qdrant_text_search_adapter import (
    QdrantTextSearchAdapter,
)
from ai_service.rag.rag_composition import build_rag_composition
from ai_service.rag.repository import ConversationSessionRepository
from tests.unit.llm_gateway.fakes import (
    FakeCircuitBreaker,
    FakeLlmCostLogRepository,
    FakeLlmProvider,
)


def _make_chunk(doc_id: str, chunk_index: int = 0, score: float = 0.9) -> SimilaritySearchResult:
    return SimilaritySearchResult(
        text=f"chunk-{doc_id}-{chunk_index}",
        score=score,
        metadata=VectorDocumentMetadata(
            document_id=doc_id,
            file_name=f"{doc_id}.txt",
            chunk_index=chunk_index,
        ),
    )


def _make_hybrid_use_case(
    *,
    hyde_service: HydeService | AsyncMock,
    query_decomposer: QueryDecomposer | AsyncMock,
    embedding_provider: AsyncMock | None = None,
    vector_store: AsyncMock | None = None,
    lexical_search: AsyncMock | None = None,
) -> tuple[HybridSearchUseCase, AsyncMock, AsyncMock, AsyncMock]:
    emb = embedding_provider or AsyncMock()
    if embedding_provider is None:
        emb.embed.return_value = [[0.1, 0.2, 0.3]]

    vec = vector_store or AsyncMock(spec=QdrantVectorAdapter)
    if vector_store is None:
        vec.find_similar.return_value = [_make_chunk("doc-vec", 0, 0.9)]

    lex = lexical_search or AsyncMock(spec=QdrantTextSearchAdapter)
    if lexical_search is None:
        lex.search_by_text.return_value = [_make_chunk("doc-lex", 0, 0.7)]

    use_case = HybridSearchUseCase(
        embedding_provider=emb,
        vector_store=vec,
        lexical_search=lex,
        reranker=AsyncMock(),
        rrf_fusion=RrfFusionService(),
        hyde_service=hyde_service,
        query_decomposer=query_decomposer,
        settings=Settings(reranker_enabled=False),
    )
    return use_case, emb, vec, lex


def _make_mock_gateway(
    tokens: list[str] | None = None,
    *,
    error: BaseException | None = None,
    fail_after_first_token: BaseException | None = None,
    captured: list[GatewayCallCommand] | None = None,
) -> MagicMock:
    gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(command: GatewayCallCommand) -> AsyncIterator[str]:
        if captured is not None:
            captured.append(command)
        if error is not None:
            raise error
        for idx, token in enumerate(tokens or []):
            yield token
            if idx == 0 and fail_after_first_token is not None:
                raise fail_after_first_token

    gateway.stream.side_effect = fake_stream
    return gateway


async def test_ac1_build_rag_composition_wires_real_llm_gateway_into_auxiliary_services() -> None:
    """수용 기준 1:
    build_rag_composition이 실제 HydeService, QueryDecomposer, ConversationalQueryRewriter에
    raw llm_provider가 아닌 동일한 실제 LlmGatewayService 인스턴스를 주입한다.
    """
    settings = Settings(
        node_env="test",
        qdrant_url="http://localhost:6333",
        qdrant_api_key="key",
        embedding_dimension=1536,
    )
    mongo_db_mock = MagicMock(spec=AsyncIOMotorDatabase)
    mongo_db_mock.__getitem__.return_value = MagicMock()
    redis_mock = MagicMock(spec=Redis)
    redis_cb_mock = MagicMock(spec=Redis)

    sentinel_raw_provider = MagicMock(name="raw_llm_provider")

    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "ai_service.rag.rag_composition.build_llm_provider",
                return_value=sentinel_raw_provider,
            )
        )
        stack.enter_context(patch("ai_service.rag.rag_composition.build_embedding_provider"))
        stack.enter_context(patch("ai_service.rag.rag_composition.AsyncQdrantClient"))
        vec_mock = stack.enter_context(patch("ai_service.rag.rag_composition.QdrantVectorAdapter"))
        vec_mock.return_value = AsyncMock()
        stack.enter_context(patch("ai_service.rag.rag_composition.QdrantTextSearchAdapter"))
        stack.enter_context(patch("ai_service.rag.rag_composition.HttpRerankerAdapter"))
        stack.enter_context(patch("ai_service.rag.rag_composition.Redis"))
        stack.enter_context(patch("ai_service.rag.rag_composition.RedisLlmCacheAdapter"))
        sem_mock = stack.enter_context(
            patch("ai_service.rag.rag_composition.RedisSemanticCacheAdapter")
        )
        sem_mock.return_value = AsyncMock()
        sess_mock = stack.enter_context(
            patch("ai_service.rag.rag_composition.ConversationSessionRepository")
        )
        sess_mock.return_value = AsyncMock()
        bm_mock = stack.enter_context(patch("ai_service.rag.rag_composition.BookmarkRepository"))
        bm_mock.return_value = AsyncMock()
        stack.enter_context(patch("ai_service.rag.rag_composition.RagasEvaluationRepository"))
        stack.enter_context(patch("ai_service.rag.rag_composition.RagasEvalService"))

        composition = await build_rag_composition(
            settings, mongo_db_mock, redis_mock, redis_cb_mock
        )

    ask_gateway = composition.ask_use_case._llm_gateway
    rewriter_gateway = composition.ask_use_case._query_rewriter._llm_gateway
    agentic_rewriter = composition.agentic_ask_use_case._query_rewriter
    hyde_gateway = composition.ask_use_case._hybrid_search._hyde_service._llm_gateway
    decomposer_gateway = composition.ask_use_case._hybrid_search._query_decomposer._llm_gateway

    assert isinstance(ask_gateway, LlmGatewayService)
    assert isinstance(rewriter_gateway, LlmGatewayService)
    assert isinstance(hyde_gateway, LlmGatewayService)
    assert isinstance(decomposer_gateway, LlmGatewayService)
    assert agentic_rewriter is not None
    assert agentic_rewriter._llm_gateway is ask_gateway
    assert rewriter_gateway is ask_gateway
    assert hyde_gateway is ask_gateway
    assert decomposer_gateway is ask_gateway
    assert rewriter_gateway is not sentinel_raw_provider
    assert hyde_gateway is not sentinel_raw_provider
    assert decomposer_gateway is not sentinel_raw_provider


async def test_ac2_rewriter_falls_back_on_all_fallbacks_failed_and_mid_stream_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """수용 기준 2:
    AllFallbacksFailedError 및 스트리밍 도중 예외 발생 시 경고 로그를 남기고 원문 질문을 반환한다.
    """
    history = [{"role": "user", "content": "연차 휴가 제도가 어떻게 되나요?"}]

    failing_gateway = _make_mock_gateway(error=AllFallbacksFailedError(["gpt-4o", "gpt-4o-mini"]))
    rewriter = ConversationalQueryRewriter(failing_gateway)

    with caplog.at_level(logging.WARNING):
        result_all_failed = await rewriter.rewrite("그것 자세히 알려줘", history)

    assert result_all_failed == "그것 자세히 알려줘"
    assert any(r.levelno == logging.WARNING for r in caplog.records)

    caplog.clear()
    mid_stream_gateway = _make_mock_gateway(
        tokens=["연차 휴가 ", "중단 전 토큰"],
        fail_after_first_token=RuntimeError("스트림 중단"),
    )
    rewriter_mid = ConversationalQueryRewriter(mid_stream_gateway)

    with caplog.at_level(logging.WARNING):
        result_mid_failed = await rewriter_mid.rewrite("그것 자세히 알려줘", history)

    assert result_mid_failed == "그것 자세히 알려줘"
    assert any(r.levelno == logging.WARNING for r in caplog.records)


async def test_ac2_ask_use_case_continues_with_original_question_when_rewrite_fails(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """수용 기준 2 (상위 유스케이스 연동):
    후속 질문 재작성 게이트웨이 호출이 AllFallbacksFailedError로 실패해도
    AskUseCase는 중단되지 않고 원문 질문으로 검색 및 답변 스트리밍을 완료한다.
    """
    captured_commands: list[GatewayCallCommand] = []
    gateway = MagicMock(spec=LlmGatewayService)

    async def routed_stream(command: GatewayCallCommand) -> AsyncIterator[str]:
        captured_commands.append(command)
        if command.feature == QUERY_REWRITE_FEATURE:
            raise AllFallbacksFailedError(["primary", "fallback"])
        yield "원문 질문 기반 답변입니다."

    gateway.stream.side_effect = routed_stream

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(
        query_embedding=[0.1, 0.2],
        chunks=[_make_chunk("doc-1", 0, 0.9)],
    )

    prompt_service = AsyncMock(spec=PromptService)
    prompt_service.execute.return_value = PromptTemplate.create(
        "rag-qa-system",
        "Context: {{context}} Date: {{currentDate}}",
        ["context", "currentDate"],
    )

    llm_cache = AsyncMock()
    llm_cache.get.return_value = None
    semantic_cache = AsyncMock()
    semantic_cache.find_similar.return_value = None

    use_case = AskUseCase(
        llm_gateway=gateway,
        hybrid_search=hybrid_search,
        get_active_prompt=prompt_service,
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        settings=Settings(semantic_cache_enabled=False),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=AsyncMock(spec=ConversationSessionRepository),
        query_rewriter=ConversationalQueryRewriter(gateway),
    )

    command = AskCommand(
        question="그것 자세히 알려줘",
        conversation_history=[{"role": "user", "content": "산업안전보건법이 뭐야?"}],
    )

    with caplog.at_level(logging.WARNING):
        events = [chunk async for chunk in use_case.execute(command)]

    assert not any(ev.startswith("__REWRITTEN_QUERY:") for ev in events)
    assert any("원문 질문 기반 답변입니다." in ev for ev in events)
    hybrid_search.execute.assert_awaited_once()
    called_search_cmd = hybrid_search.execute.await_args.args[0]
    assert called_search_cmd.query == "그것 자세히 알려줘"
    assert [cmd.feature for cmd in captured_commands] == [QUERY_REWRITE_FEATURE, "rag-qa-system"]
    assert any(r.levelno == logging.WARNING for r in caplog.records)


@pytest.mark.parametrize(
    "gateway_kwargs",
    [
        {"error": AllFallbacksFailedError(["primary"])},
        {"tokens": []},
        {"tokens": ["   ", "\n\t"]},
    ],
)
async def test_ac3_hybrid_search_with_real_hyde_service_skips_extra_embedding_on_error_or_blank(
    gateway_kwargs: dict[str, object],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """수용 기준 3:
    use_hyde=True에서 실제 HydeService가 게이트웨이 예외 또는 빈/공백 응답을 받으면
    추가 임베딩 없이 메인 벡터+키워드 검색을 완료해 HybridSearchResult를 반환한다.
    """
    gateway = _make_mock_gateway(**gateway_kwargs)  # type: ignore[arg-type]
    hyde_service = HydeService(gateway)
    decomposer = AsyncMock(spec=QueryDecomposer)
    decomposer.should_decompose.return_value = False

    use_case, emb, vec, lex = _make_hybrid_use_case(
        hyde_service=hyde_service,
        query_decomposer=decomposer,
    )

    with caplog.at_level(logging.WARNING):
        result = await use_case.execute(
            HybridSearchCommand(question="연차 휴가 사용 규정 안내", use_hyde=True)
        )

    assert isinstance(result, HybridSearchResult)
    assert result.query_embedding == [0.1, 0.2, 0.3]
    assert len(result.chunks) > 0
    assert emb.embed.await_count == 1
    assert vec.find_similar.await_count == 1
    assert lex.search_by_text.await_count == 1
    assert any(r.levelno == logging.WARNING for r in caplog.records)


async def test_ac4_hybrid_search_completes_when_decomposer_returns_empty_list() -> None:
    """수용 기준 4 (누락 케이스 보완):
    should_decompose가 참인 복합 질문에서 QueryDecomposer.decompose가 []를 반환하면
    원문 질문 기반 메인 벡터 검색 1회와 키워드 검색 1회로 결과를 반환한다.
    """
    hyde = AsyncMock(spec=HydeService)
    hyde.generate_hypothetical_document.return_value = None
    decomposer = AsyncMock(spec=QueryDecomposer)
    decomposer.should_decompose.return_value = True
    decomposer.decompose.return_value = []

    use_case, _, vec, lex = _make_hybrid_use_case(
        hyde_service=hyde,
        query_decomposer=decomposer,
    )

    result = await use_case.execute(
        HybridSearchCommand(question="연차 기준 그리고 반차 규정은 어떻게 되나요?", use_hyde=False)
    )

    assert isinstance(result, HybridSearchResult)
    assert len(result.chunks) > 0
    decomposer.decompose.assert_awaited_once()
    assert vec.find_similar.await_count == 1
    assert lex.search_by_text.await_count == 1
    assert lex.search_by_text.await_args.args[0] == "연차 기준 그리고 반차 규정은 어떻게 되나요?"


@pytest.mark.parametrize(
    "gateway_kwargs",
    [
        {"error": AllFallbacksFailedError(["primary"])},
        {"tokens": []},
        {"tokens": ["-\n   "]},
    ],
)
async def test_ac4_hybrid_search_with_real_decomposer_falls_back_on_error_or_empty(
    gateway_kwargs: dict[str, object],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """수용 기준 4 (실제 QueryDecomposer 연동):
    복합 질문에서 QueryDecomposer의 게이트웨이 호출이 실패하거나 빈 응답을 받아도
    전체 검색이 실패하지 않고 원문 기반 벡터 1회 + 키워드 1회로 결과를 반환한다.
    """
    hyde = AsyncMock(spec=HydeService)
    hyde.generate_hypothetical_document.return_value = None
    decomposer = QueryDecomposer(_make_mock_gateway(**gateway_kwargs))  # type: ignore[arg-type]

    use_case, _, vec, lex = _make_hybrid_use_case(
        hyde_service=hyde,
        query_decomposer=decomposer,
    )

    question = "연차 휴가 기준 그리고 병가 신청 절차는 무엇인가요?"
    with caplog.at_level(logging.WARNING):
        result = await use_case.execute(HybridSearchCommand(question=question, use_hyde=False))

    assert isinstance(result, HybridSearchResult)
    assert len(result.chunks) > 0
    assert vec.find_similar.await_count == 1
    assert lex.search_by_text.await_count == 1
    assert lex.search_by_text.await_args.args[0] == question
    assert any(r.levelno == logging.WARNING for r in caplog.records)


async def test_ac5_second_embed_cancelled_error_and_decompose_cancelled_error_propagate() -> None:
    """수용 기준 5 보강:
    2차 HyDE 임베딩 호출 또는 decompose_task에서 asyncio.CancelledError 발생 시
    예외를 삼키지 않고 호출자로 전파한다.
    """
    hyde = AsyncMock(spec=HydeService)
    hyde.generate_hypothetical_document.return_value = "유효한 가설 문서"
    decomposer = AsyncMock(spec=QueryDecomposer)
    decomposer.should_decompose.return_value = False

    emb = AsyncMock()
    emb.embed.side_effect = [[[0.1, 0.2, 0.3]], asyncio.CancelledError()]

    use_case, _, _, _ = _make_hybrid_use_case(
        hyde_service=hyde,
        query_decomposer=decomposer,
        embedding_provider=emb,
    )

    with pytest.raises(asyncio.CancelledError):
        await use_case.execute(HybridSearchCommand(question="질문입니다", use_hyde=True))

    hyde_none = AsyncMock(spec=HydeService)
    hyde_none.generate_hypothetical_document.return_value = None
    decomposer_cancelled = AsyncMock(spec=QueryDecomposer)
    decomposer_cancelled.should_decompose.return_value = True
    decomposer_cancelled.decompose.side_effect = asyncio.CancelledError()

    use_case_dec, _, _, _ = _make_hybrid_use_case(
        hyde_service=hyde_none,
        query_decomposer=decomposer_cancelled,
    )

    with pytest.raises(asyncio.CancelledError):
        await use_case_dec.execute(HybridSearchCommand(question="A 그리고 B", use_hyde=False))


async def test_ac5_main_embed_and_aux_tasks_fail_simultaneously_without_unawaited_warning() -> None:
    """메인 임베딩과 보조 태스크가 동시에 실패해도 메인 예외를 전파하고 누수가 없다."""
    emb = AsyncMock()
    emb.embed.side_effect = RuntimeError("메인 임베딩 실패")

    hyde = AsyncMock(spec=HydeService)
    hyde.generate_hypothetical_document.side_effect = RuntimeError("HyDE 실패")

    decomposer = AsyncMock(spec=QueryDecomposer)
    decomposer.should_decompose.return_value = True
    decomposer.decompose.side_effect = RuntimeError("분해 실패")

    use_case, _, _, _ = _make_hybrid_use_case(
        hyde_service=hyde,
        query_decomposer=decomposer,
        embedding_provider=emb,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with pytest.raises(RuntimeError, match="메인 임베딩 실패"):
            await use_case.execute(HybridSearchCommand(question="A 그리고 B", use_hyde=True))

    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


async def test_sub_query_dedup_handles_whitespace_padded_original_query() -> None:
    """원문 쿼리에 앞뒤 공백이 있어도 strip 기준 동일한 서브쿼리는 중복 검색에서 제외한다."""
    hyde = AsyncMock(spec=HydeService)
    hyde.generate_hypothetical_document.return_value = None
    decomposer = AsyncMock(spec=QueryDecomposer)
    decomposer.should_decompose.return_value = True
    decomposer.decompose.return_value = ["A 그리고 B", "서브 1", "  서브 1  "]

    use_case, _, _, lex = _make_hybrid_use_case(
        hyde_service=hyde,
        query_decomposer=decomposer,
    )

    await use_case.execute(HybridSearchCommand(question="  A 그리고 B  ", use_hyde=False))

    called_queries = [call.args[0] for call in lex.search_by_text.await_args_list]
    assert called_queries == ["  A 그리고 B  ", "서브 1"]


async def test_ac6_boundary_inputs_never_call_gateway() -> None:
    """수용 기준 6:
    rewrite("", history), rewrite("그것?", []), decompose("   ") 호출 시
    LlmGatewayService.stream을 호출하지 않고 안전 값을 반환한다.
    """
    gateway = _make_mock_gateway(["호출되면 안 됨"])
    rewriter = ConversationalQueryRewriter(gateway)
    decomposer = QueryDecomposer(gateway)
    history = [{"role": "user", "content": "이전 질문"}]

    assert await rewriter.rewrite("", history) == ""
    assert await rewriter.rewrite("그것?", []) == "그것?"
    assert await decomposer.decompose("   ") == []
    gateway.stream.assert_not_called()


async def test_ac7_real_llm_gateway_circuit_breaker_fallback_and_cost_tracking() -> None:
    """수용 기준 7 (실제 LlmGatewayService + CircuitBreaker + Fallback + CostTracking 연동):
    주 모델 서킷이 OPEN 상태일 때 세 보조 서비스가 폴백 모델로 자동 전환되어 성공하고,
    각각의 feature와 tenant(기본 'default' 및 명시 값)가 비용 로그에 기록된다.
    """
    llm = FakeLlmProvider(
        {
            "primary-model": RuntimeError("서킷 OPEN으로 호출되면 안 됨"),
            "fallback-model": ["- 서브 질문 1\n- 서브 질문 2"],
        }
    )
    breaker = FakeCircuitBreaker(blocked={"primary-model"})
    fallback = FallbackService(llm, breaker)
    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(cost_repo, {})
    routing = LlmRoutingService(
        Settings(
            llm_provider="ollama",
            ollama_model="primary-model",
            llm_fallback_chain="fallback-model",
        )
    )
    gateway = LlmGatewayService(fallback, cost_tracking, routing)

    rewriter = ConversationalQueryRewriter(gateway)
    hyde = HydeService(gateway)
    decomposer = QueryDecomposer(gateway)

    history = [{"role": "user", "content": "이전 질문"}]
    rewritten_default = await rewriter.rewrite("그것 알려줘", history)
    rewritten_custom = await rewriter.rewrite("그것 알려줘", history, tenant="tenant-alpha")

    hyde_default = await hyde.generate_hypothetical_document("연차 휴가 사용 규정")
    hyde_custom = await hyde.generate_hypothetical_document(
        "연차 휴가 사용 규정", tenant="tenant-beta"
    )

    decomposed_default = await decomposer.decompose("A 그리고 B")
    decomposed_custom = await decomposer.decompose("A 그리고 B", tenant="tenant-gamma")

    assert rewritten_default == "- 서브 질문 1\n- 서브 질문 2"
    assert rewritten_custom == "- 서브 질문 1\n- 서브 질문 2"
    assert hyde_default == "- 서브 질문 1\n- 서브 질문 2"
    assert hyde_custom == "- 서브 질문 1\n- 서브 질문 2"
    assert decomposed_default == ["서브 질문 1", "서브 질문 2"]
    assert decomposed_custom == ["서브 질문 1", "서브 질문 2"]

    # 서킷 OPEN된 주 모델은 한 번도 직접 호출되지 않았어야 한다
    assert "primary-model" not in llm.called_models
    assert llm.called_models == ["fallback-model"] * 6

    recorded = [(log.feature, log.tenant, log.model, log.fallback_used) for log in cost_repo.logs]
    assert recorded == [
        (QUERY_REWRITE_FEATURE, "default", "fallback-model", True),
        (QUERY_REWRITE_FEATURE, "tenant-alpha", "fallback-model", True),
        (HYDE_FEATURE, "default", "fallback-model", True),
        (HYDE_FEATURE, "tenant-beta", "fallback-model", True),
        (QUERY_DECOMPOSE_FEATURE, "default", "fallback-model", True),
        (QUERY_DECOMPOSE_FEATURE, "tenant-gamma", "fallback-model", True),
    ]
