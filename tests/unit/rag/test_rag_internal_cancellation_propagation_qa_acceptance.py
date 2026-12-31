import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable
from unittest.mock import AsyncMock, MagicMock

import pytest
from redis.asyncio import Redis

from ai_service.core.config import Settings
from ai_service.knowledge.schemas import SimilaritySearchResult, VectorDocumentMetadata
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.schemas import GatewayCallCommand
from ai_service.observability.service import RagasEvalService
from ai_service.prompt.schemas import PromptTemplate
from ai_service.prompt.service import PromptService
from ai_service.rag.application.agentic_ask_use_case import AgenticAskUseCase
from ai_service.rag.application.ask_command import AskCommand
from ai_service.rag.application.ask_use_case import AskUseCase
from ai_service.rag.application.cancellation import (
    collect_stream_with_cancel,
    is_cancelled_requested,
)
from ai_service.rag.application.command.agentic_ask_command import AgenticAskCommand
from ai_service.rag.application.command.hybrid_search_command import HybridSearchCommand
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
from ai_service.rag.application.hyde_service import HydeService
from ai_service.rag.application.query_complexity_router import QueryComplexityRouter
from ai_service.rag.application.query_decomposer_service import QueryDecomposer
from ai_service.rag.application.query_refiner_service import QueryRefinerService
from ai_service.rag.application.rrf_fusion_service import RrfFusionService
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


class _TrackingStream:
    def __init__(
        self,
        tokens: list[str],
        *,
        on_first_token: Callable[[], None] | None = None,
    ) -> None:
        self._tokens = tokens
        self._index = 0
        self._on_first_token = on_first_token
        self.pulled: list[str] = []
        self.closed = False

    def __aiter__(self) -> "_TrackingStream":
        return self

    async def __anext__(self) -> str:
        if self._index >= len(self._tokens):
            raise StopAsyncIteration
        await asyncio.sleep(0)
        token = self._tokens[self._index]
        self._index += 1
        self.pulled.append(token)
        if self._index == 1 and self._on_first_token is not None:
            self._on_first_token()
        return token

    async def aclose(self) -> None:
        self.closed = True


class _SyncCloseTrackingStream(_TrackingStream):
    def aclose(self) -> None:  # type: ignore[override]
        self.closed = True


def _make_chunk(
    document_id: str = "doc-1",
    file_name: str = "policy.pdf",
    chunk_index: int = 0,
    text: str = "연차 유급휴가는 15일입니다.",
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
    prompt_service = AsyncMock(spec=PromptService)
    prompt_service.execute.return_value = PromptTemplate.create(
        "rag-qa-system",
        "Context: {{context}}\nDate: {{currentDate}}",
        ["context", "currentDate"],
    )
    return prompt_service


def _make_consumer(
    *,
    redis_mock: MagicMock,
    route: str,
    ask_use_case: AskUseCase | MagicMock | None = None,
    agentic_ask_use_case: AgenticAskUseCase | MagicMock | None = None,
    session_repo: MagicMock,
    ragas_eval_service: MagicMock | None = None,
) -> AskRequestedConsumer:
    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = route
    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    composition = RagComposition(
        ask_use_case=ask_use_case or MagicMock(spec=AskUseCase),
        agentic_ask_use_case=agentic_ask_use_case or MagicMock(spec=AgenticAskUseCase),
        query_complexity_router=router_mock,
        rag_validator=validator_mock,
        secret_pii_scanner=SecretPiiScanner(),
        get_session_use_case=MagicMock(spec=GetSessionUseCase),
        get_sessions_use_case=MagicMock(spec=GetSessionsUseCase),
        delete_session_use_case=MagicMock(),
        session_repo=session_repo,
        budget=IterationBudget.of(3, 1000, 5000),
        confidence_threshold=0.8,
        hyde_max_query_words=5,
        guardrail_enabled=False,
        ragas_eval_service=ragas_eval_service,
    )
    return AskRequestedConsumer("localhost:9092", redis_mock, composition)


# ---------------------------------------------------------------------------
# AC-1: HybridSearchUseCase 진입 전 취소 시 외부 호출 0회 + 빈 결과 즉시 반환
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async_cb", [False, True])
async def test_ac1_hybrid_search_cancels_before_entry_with_zero_external_calls(
    is_async_cb: bool,
) -> None:
    embedding_provider = AsyncMock()
    vector_store = AsyncMock()
    lexical_search = AsyncMock()
    reranker = AsyncMock()
    hyde_service = AsyncMock(spec=HydeService)
    query_decomposer = MagicMock(spec=QueryDecomposer)
    query_decomposer.should_decompose.return_value = True
    query_decomposer.decompose = AsyncMock()

    use_case = HybridSearchUseCase(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        lexical_search=lexical_search,
        reranker=reranker,
        rrf_fusion=RrfFusionService(),
        hyde_service=hyde_service,
        query_decomposer=query_decomposer,
        settings=Settings(reranker_enabled=True),
    )

    async def async_true() -> bool:
        return True

    callback = async_true if is_async_cb else (lambda: True)
    result = await use_case.execute(
        HybridSearchCommand(
            question="연차 휴가 규정 그리고 퇴직금 정산 기준",
            top_k=5,
            use_hyde=True,
            is_cancelled=callback,
        )
    )

    assert result == HybridSearchResult(query_embedding=[], chunks=[])
    query_decomposer.should_decompose.assert_not_called()
    embedding_provider.embed.assert_not_called()
    hyde_service.generate_hypothetical_document.assert_not_called()
    query_decomposer.decompose.assert_not_called()
    vector_store.find_similar.assert_not_called()
    lexical_search.search_by_text.assert_not_called()
    reranker.rerank.assert_not_called()


# ---------------------------------------------------------------------------
# AC-2: HybridSearchUseCase Step 2 완료 직후 취소 시 Step 4 리랭커 건너뜀
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("reranker_enabled", [True, False])
async def test_ac2_hybrid_search_cancels_after_step2_skips_rrf_and_reranker(
    reranker_enabled: bool,
) -> None:
    cancelled = False

    embedding_provider = AsyncMock()
    embedding_provider.embed.side_effect = [
        [[0.1, 0.2, 0.3]],
        [[0.4, 0.5, 0.6]],
    ]
    hyde_service = AsyncMock(spec=HydeService)
    hyde_service.generate_hypothetical_document.return_value = "가설 문서 내용"
    query_decomposer = MagicMock(spec=QueryDecomposer)
    query_decomposer.should_decompose.return_value = True
    query_decomposer.decompose = AsyncMock(return_value=["서브 질문 1"])

    async def vector_search(*_args: object) -> list[SimilaritySearchResult]:
        return [_make_chunk("doc-v", chunk_index=0, score=0.9)]

    async def lexical_search_fn(*_args: object) -> list[SimilaritySearchResult]:
        nonlocal cancelled
        cancelled = True
        return [_make_chunk("doc-l", chunk_index=0, score=0.8)]

    vector_store = AsyncMock()
    vector_store.find_similar.side_effect = vector_search
    lexical_search = AsyncMock()
    lexical_search.search_by_text.side_effect = lexical_search_fn
    reranker = AsyncMock()
    rrf_fusion = MagicMock(spec=RrfFusionService)

    use_case = HybridSearchUseCase(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        lexical_search=lexical_search,
        reranker=reranker,
        rrf_fusion=rrf_fusion,
        hyde_service=hyde_service,
        query_decomposer=query_decomposer,
        settings=Settings(reranker_enabled=reranker_enabled),
    )

    result = await use_case.execute(
        HybridSearchCommand(
            question="연차 휴가 그리고 퇴직금 기준",
            use_hyde=True,
            is_cancelled=lambda: cancelled,
        )
    )

    assert result == HybridSearchResult(query_embedding=[0.1, 0.2, 0.3], chunks=[])
    assert vector_store.find_similar.await_count == 2
    assert lexical_search.search_by_text.await_count == 2
    rrf_fusion.fuse.assert_not_called()
    reranker.rerank.assert_not_called()


@pytest.mark.asyncio
async def test_ac2_consumer_e2e_cancels_before_reranker_emits_only_done_is_cancelled() -> None:
    cancel_in_redis = False

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(side_effect=lambda _key: b"1" if cancel_in_redis else None)

    embedding_provider = AsyncMock()
    embedding_provider.embed.return_value = [[0.1, 0.2, 0.3]]

    async def vector_then_cancel(*_args: object) -> list[SimilaritySearchResult]:
        nonlocal cancel_in_redis
        cancel_in_redis = True
        return [_make_chunk("doc-1")]

    vector_store = AsyncMock()
    vector_store.find_similar.side_effect = vector_then_cancel
    lexical_search = AsyncMock()
    lexical_search.search_by_text.return_value = [_make_chunk("doc-2")]
    reranker = AsyncMock()

    llm_gateway = MagicMock(spec=LlmGatewayService)
    real_hybrid_search = HybridSearchUseCase(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        lexical_search=lexical_search,
        reranker=reranker,
        rrf_fusion=RrfFusionService(),
        hyde_service=HydeService(llm_gateway),
        query_decomposer=QueryDecomposer(llm_gateway),
        settings=Settings(reranker_enabled=True),
    )

    llm_cache = AsyncMock()
    llm_cache.get.return_value = None
    semantic_cache = AsyncMock()
    semantic_cache.find_similar.return_value = None

    session = ConversationSession.create("user-1", "리랭커 전 취소")
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=session)
    session_repo.update = AsyncMock(return_value=session)
    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    ask_use_case = AskUseCase(
        llm_gateway=llm_gateway,
        hybrid_search=real_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        settings=Settings(semantic_cache_enabled=False),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo,
        query_rewriter=ConversationalQueryRewriter(llm_gateway),
        critique_generator=CritiqueGeneratorService(llm_gateway),
    )

    consumer = _make_consumer(
        redis_mock=redis_mock,
        route="simple",
        ask_use_case=ask_use_case,
        session_repo=session_repo,
        ragas_eval_service=ragas_mock,
    )

    await consumer._process(
        AskRequestedMessage(
            job_id="job-cancel-before-reranker",
            user_id="user-1",
            question="리랭커 전 취소 질문",
            use_hyde=False,
            session_id=session.get_session_id(),
        )
    )

    reranker.rerank.assert_not_called()
    llm_gateway.stream.assert_not_called()
    ragas_mock.evaluate.assert_not_called()

    events = [call.args[1] for call in redis_mock.xadd.await_args_list]
    assert not any(ev.get("type") in {"sources", "token"} for ev in events)
    done_events = [ev for ev in events if ev.get("type") == "done"]
    assert len(done_events) == 1
    assert json.loads(done_events[0]["data"]) == {"isCancelled": True}


# ---------------------------------------------------------------------------
# AC-3: Step 1(HyDE) 직후 및 Step 1.5(HyDE 임베딩) 직후 취소 + 실제 스트림 정리
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("embed_fails", [False, True])
async def test_ac3_hybrid_search_cancels_after_step1_5_hyde_embedding_including_error_path(
    embed_fails: bool,
) -> None:
    cancelled = False
    embed_calls = 0

    async def embed_side_effect(_texts: list[str]) -> list[list[float]]:
        nonlocal cancelled, embed_calls
        embed_calls += 1
        if embed_calls == 2:
            cancelled = True
            if embed_fails:
                raise RuntimeError("embedding service timeout")
            return [[0.4, 0.5, 0.6]]
        return [[0.1, 0.2, 0.3]]

    embedding_provider = AsyncMock()
    embedding_provider.embed.side_effect = embed_side_effect
    hyde_service = AsyncMock(spec=HydeService)
    hyde_service.generate_hypothetical_document.return_value = "가설 문서 본문"
    query_decomposer = MagicMock(spec=QueryDecomposer)
    query_decomposer.should_decompose.return_value = False
    query_decomposer.decompose = AsyncMock()
    vector_store = AsyncMock()
    lexical_search = AsyncMock()
    reranker = AsyncMock()

    use_case = HybridSearchUseCase(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        lexical_search=lexical_search,
        reranker=reranker,
        rrf_fusion=RrfFusionService(),
        hyde_service=hyde_service,
        query_decomposer=query_decomposer,
        settings=Settings(reranker_enabled=True),
    )

    result = await use_case.execute(
        HybridSearchCommand(
            question="연차 휴가 사용 규정",
            use_hyde=True,
            is_cancelled=lambda: cancelled,
        )
    )

    assert result == HybridSearchResult(query_embedding=[0.1, 0.2, 0.3], chunks=[])
    assert embedding_provider.embed.await_count == 2
    vector_store.find_similar.assert_not_called()
    lexical_search.search_by_text.assert_not_called()
    reranker.rerank.assert_not_called()


@pytest.mark.asyncio
async def test_ac3_hybrid_search_real_hyde_and_decomposer_mid_stream_cancel_closes_streams(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cancelled = False

    def mark_cancelled() -> None:
        nonlocal cancelled
        cancelled = True

    hyde_stream = _TrackingStream(["가설1 ", "가설2 ", "가설3"], on_first_token=mark_cancelled)
    decompose_stream = _TrackingStream(
        ["- 서브1\n", "- 서브2\n", "- 서브3"], on_first_token=mark_cancelled
    )

    llm_gateway = MagicMock(spec=LlmGatewayService)

    def dispatch(cmd: GatewayCallCommand) -> _TrackingStream:
        if cmd.feature == "rag-hyde":
            return hyde_stream
        return decompose_stream

    llm_gateway.stream.side_effect = dispatch

    embedding_provider = AsyncMock()
    embedding_provider.embed.return_value = [[0.1, 0.2, 0.3]]
    vector_store = AsyncMock()
    lexical_search = AsyncMock()
    reranker = AsyncMock()

    use_case = HybridSearchUseCase(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        lexical_search=lexical_search,
        reranker=reranker,
        rrf_fusion=RrfFusionService(),
        hyde_service=HydeService(llm_gateway),
        query_decomposer=QueryDecomposer(llm_gateway),
        settings=Settings(reranker_enabled=True),
    )

    async def async_check() -> bool:
        return cancelled

    with caplog.at_level(logging.WARNING):
        result = await use_case.execute(
            HybridSearchCommand(
                question="연차 휴가 그리고 퇴직금 규정",
                use_hyde=True,
                is_cancelled=async_check,
            )
        )

    assert result == HybridSearchResult(query_embedding=[0.1, 0.2, 0.3], chunks=[])
    assert hyde_stream.closed is True
    assert hyde_stream.pulled == ["가설1 "]
    assert decompose_stream.closed is True
    assert decompose_stream.pulled == ["- 서브1\n"]
    assert embedding_provider.embed.await_count == 1
    vector_store.find_similar.assert_not_called()
    lexical_search.search_by_text.assert_not_called()
    reranker.rerank.assert_not_called()
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


# ---------------------------------------------------------------------------
# AC-4: 4개 보조/비평 LLM 서비스 호출 전·스트림 첫 토큰 후 취소 및 aclose() 보장
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac4_auxiliary_and_critique_services_cancel_after_first_token_with_async_callback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1. ConversationalQueryRewriter.rewrite
    c1 = False

    def flip1() -> None:
        nonlocal c1
        c1 = True

    s1 = _TrackingStream(["재작성1 ", "재작성2 ", "재작성3"], on_first_token=flip1)
    gw1 = MagicMock(spec=LlmGatewayService)
    gw1.stream.return_value = s1

    async def check1() -> bool:
        return c1

    # 2. HydeService.generate_hypothetical_document & generate_hypothetical
    c2 = False

    def flip2() -> None:
        nonlocal c2
        c2 = True

    s2 = _TrackingStream(["가설1 ", "가설2 ", "가설3"], on_first_token=flip2)
    gw2 = MagicMock(spec=LlmGatewayService)
    gw2.stream.return_value = s2

    async def check2() -> bool:
        return c2

    c2_raw = False

    def flip2_raw() -> None:
        nonlocal c2_raw
        c2_raw = True

    s2_raw = _TrackingStream(["원시1 ", "원시2 ", "원시3"], on_first_token=flip2_raw)
    gw2_raw = MagicMock(spec=LlmGatewayService)
    gw2_raw.stream.return_value = s2_raw

    async def check2_raw() -> bool:
        return c2_raw

    # 3. QueryDecomposer.decompose
    c3 = False

    def flip3() -> None:
        nonlocal c3
        c3 = True

    s3 = _TrackingStream(["- 서브1\n", "- 서브2\n", "- 서브3"], on_first_token=flip3)
    gw3 = MagicMock(spec=LlmGatewayService)
    gw3.stream.return_value = s3

    async def check3() -> bool:
        return c3

    # 4. CritiqueGeneratorService.generate
    c4 = False

    def flip4() -> None:
        nonlocal c4
        c4 = True

    s4 = _TrackingStream(
        ['{"answered": ', 'true, "confidence": ', "0.95}"], on_first_token=flip4
    )
    gw4 = MagicMock(spec=LlmGatewayService)
    gw4.stream.return_value = s4

    async def check4() -> bool:
        return c4

    with caplog.at_level(logging.WARNING):
        rewritten = await ConversationalQueryRewriter(gw1).rewrite(
            "그것 상세 조건",
            [{"role": "user", "content": "연차 규정"}],
            is_cancelled=check1,
        )
        hyde_doc = await HydeService(gw2).generate_hypothetical_document(
            "연차 휴가 사용 규정", is_cancelled=check2
        )
        hyde_raw = await HydeService(gw2_raw).generate_hypothetical(
            "연차 휴가 사용 규정", is_cancelled=check2_raw
        )
        decomposed = await QueryDecomposer(gw3).decompose(
            "연차 그리고 퇴직금 규정", is_cancelled=check3
        )
        critique = await CritiqueGeneratorService(gw4).generate(
            "연차 규정?",
            "연차는 15일입니다.",
            [_make_chunk()],
            is_cancelled=check4,
        )

    assert rewritten == "그것 상세 조건"
    assert s1.pulled == ["재작성1 "]
    assert s1.closed is True

    assert hyde_doc is None
    assert s2.pulled == ["가설1 "]
    assert s2.closed is True

    assert hyde_raw == ""
    assert s2_raw.pulled == ["원시1 "]
    assert s2_raw.closed is True

    assert decomposed == []
    assert s3.pulled == ["- 서브1\n"]
    assert s3.closed is True

    assert critique.is_satisfied(0.0) is False
    assert critique.get_confidence() == 0.0
    assert critique.get_missing() == []
    assert critique.get_next_query() == ""
    assert s4.pulled == ['{"answered": ']
    assert s4.closed is True

    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


@pytest.mark.asyncio
async def test_ac4_auxiliary_and_critique_services_cancel_before_stream_call(
    caplog: pytest.LogCaptureFixture,
) -> None:
    gateway = MagicMock(spec=LlmGatewayService)

    async def always_true() -> bool:
        return True

    with caplog.at_level(logging.WARNING):
        rewritten = await ConversationalQueryRewriter(gateway).rewrite(
            "그건 뭐야?",
            [{"role": "user", "content": "이전 질문"}],
            is_cancelled=always_true,
        )
        hyde_doc = await HydeService(gateway).generate_hypothetical_document(
            "연차 휴가 사용 규정", is_cancelled=always_true
        )
        hyde_raw = await HydeService(gateway).generate_hypothetical(
            "연차 휴가 사용 규정", is_cancelled=always_true
        )
        decomposed = await QueryDecomposer(gateway).decompose(
            "A 그리고 B", is_cancelled=always_true
        )
        critique = await CritiqueGeneratorService(gateway).generate(
            "질문", "답변", [_make_chunk()], is_cancelled=always_true
        )

    assert rewritten == "그건 뭐야?"
    assert hyde_doc is None
    assert hyde_raw == ""
    assert decomposed == []
    assert critique.is_satisfied(0.0) is False
    assert critique.get_confidence() == 0.0
    assert critique.get_missing() == []
    assert critique.get_next_query() == ""
    gateway.stream.assert_not_called()
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


# ---------------------------------------------------------------------------
# AC-5: AskUseCase / AgenticAskUseCase / AskRequestedConsumer 종단 취소 연동
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["normal", "llm_cache_hit", "semantic_cache_hit"])
async def test_ac5_consumer_e2e_mid_critique_cancel_across_normal_and_cache_paths(
    scenario: str,
) -> None:
    cancel_in_redis = False
    critique_stream: _TrackingStream | None = None

    def mark_cancelled() -> None:
        nonlocal cancel_in_redis
        cancel_in_redis = True

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(side_effect=lambda _key: b"1" if cancel_in_redis else None)

    llm_gateway = MagicMock(spec=LlmGatewayService)

    def stream_dispatch(cmd: GatewayCallCommand) -> AsyncIterator[str]:
        nonlocal critique_stream
        if cmd.feature == "rag-critique":
            critique_stream = _TrackingStream(
                ['{"answered": ', 'true, "confidence": ', "0.95}"],
                on_first_token=mark_cancelled,
            )
            return critique_stream

        async def answer_gen() -> AsyncIterator[str]:
            yield "정상 답변 본문입니다."

        return answer_gen()

    llm_gateway.stream.side_effect = stream_dispatch

    embedding_provider = AsyncMock()
    embedding_provider.embed.return_value = [[0.1, 0.2, 0.3]]
    vector_store = AsyncMock()
    vector_store.find_similar.return_value = [_make_chunk("doc-1")]
    lexical_search = AsyncMock()
    lexical_search.search_by_text.return_value = []
    reranker = AsyncMock()

    real_hybrid_search = HybridSearchUseCase(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        lexical_search=lexical_search,
        reranker=reranker,
        rrf_fusion=RrfFusionService(),
        hyde_service=HydeService(llm_gateway),
        query_decomposer=QueryDecomposer(llm_gateway),
        settings=Settings(reranker_enabled=False),
    )

    llm_cache = AsyncMock()
    llm_cache.get.return_value = "L1 캐시 답변입니다." if scenario == "llm_cache_hit" else None
    semantic_cache = AsyncMock()
    semantic_cache.find_similar.return_value = (
        SemanticCacheHit(answer="L2 시맨틱 캐시 답변입니다.", score=0.96)
        if scenario == "semantic_cache_hit"
        else None
    )

    session = ConversationSession.create("user-1", f"비평 취소-{scenario}")
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=session)
    session_repo.update = AsyncMock(return_value=session)
    ragas_mock = MagicMock(spec=RagasEvalService)
    ragas_mock.evaluate = AsyncMock()

    ask_use_case = AskUseCase(
        llm_gateway=llm_gateway,
        hybrid_search=real_hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        settings=Settings(
            semantic_cache_enabled=(scenario == "semantic_cache_hit"),
            semantic_cache_threshold=0.85,
        ),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo,
        query_rewriter=ConversationalQueryRewriter(llm_gateway),
        critique_generator=CritiqueGeneratorService(llm_gateway),
    )

    consumer = _make_consumer(
        redis_mock=redis_mock,
        route="simple",
        ask_use_case=ask_use_case,
        session_repo=session_repo,
        ragas_eval_service=ragas_mock,
    )

    await consumer._process(
        AskRequestedMessage(
            job_id=f"job-cancel-critique-{scenario}",
            user_id="user-1",
            question="연차 규정 알려줘",
            use_hyde=False,
            session_id=session.get_session_id(),
        )
    )

    assert critique_stream is not None
    assert critique_stream.closed is True
    assert critique_stream.pulled == ['{"answered": ']

    done_events = [
        call.args[1]
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "done"
    ]
    assert len(done_events) == 1
    assert json.loads(done_events[0]["data"]) == {"isCancelled": True}

    session_repo.update.assert_awaited_once()
    saved_turn = session_repo.update.await_args.args[0].turns[-1]
    assert saved_turn.is_cancelled is True
    assert saved_turn.confidence is None
    ragas_mock.evaluate.assert_not_called()


@pytest.mark.asyncio
async def test_ac5_consumer_e2e_mid_rewrite_cancel_stops_before_search() -> None:
    cancel_in_redis = False
    rewrite_stream: _TrackingStream | None = None

    def mark_cancelled() -> None:
        nonlocal cancel_in_redis
        cancel_in_redis = True

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(side_effect=lambda _key: b"1" if cancel_in_redis else None)

    llm_gateway = MagicMock(spec=LlmGatewayService)

    def stream_dispatch(cmd: GatewayCallCommand) -> AsyncIterator[str]:
        nonlocal rewrite_stream
        assert cmd.feature == "rag-query-rewrite"
        rewrite_stream = _TrackingStream(
            ["연차 ", "휴가 ", "이월 규정"],
            on_first_token=mark_cancelled,
        )
        return rewrite_stream

    llm_gateway.stream.side_effect = stream_dispatch

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    llm_cache = AsyncMock()
    semantic_cache = AsyncMock()

    session = ConversationSession.create("user-1", "연차 휴가 규정").append_turn(
        "연차 휴가 규정 알려줘", "연차는 15일입니다."
    )
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=session)
    session_repo.update = AsyncMock(return_value=session)

    ask_use_case = AskUseCase(
        llm_gateway=llm_gateway,
        hybrid_search=hybrid_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        settings=Settings(semantic_cache_enabled=False),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo,
        query_rewriter=ConversationalQueryRewriter(llm_gateway),
        critique_generator=CritiqueGeneratorService(llm_gateway),
    )

    consumer = _make_consumer(
        redis_mock=redis_mock,
        route="simple",
        ask_use_case=ask_use_case,
        session_repo=session_repo,
    )

    await consumer._process(
        AskRequestedMessage(
            job_id="job-cancel-rewrite",
            user_id="user-1",
            question="그것 이월도 되나요?",
            use_hyde=False,
            session_id=session.get_session_id(),
        )
    )

    assert rewrite_stream is not None
    assert rewrite_stream.closed is True
    assert rewrite_stream.pulled == ["연차 "]
    hybrid_search.execute.assert_not_called()

    events = [call.args[1] for call in redis_mock.xadd.await_args_list]
    progress_payloads = [
        json.loads(ev["data"]) for ev in events if ev.get("type") == "progress"
    ]
    assert not any("rewrittenQuery" in payload for payload in progress_payloads)
    done_events = [ev for ev in events if ev.get("type") == "done"]
    assert len(done_events) == 1
    assert json.loads(done_events[0]["data"]) == {"isCancelled": True}


@pytest.mark.asyncio
async def test_ac5_agentic_multi_iteration_propagates_cancel_and_stops_mid_second_critique() -> (
    None
):
    cancelled = False
    critique_call_count = 0
    second_critique_stream: _TrackingStream | None = None
    captured_search_commands: list[HybridSearchCommand] = []
    progress_events: list[dict] = []

    def mark_cancelled() -> None:
        nonlocal cancelled
        cancelled = True

    llm_gateway = MagicMock(spec=LlmGatewayService)

    def stream_dispatch(cmd: GatewayCallCommand) -> AsyncIterator[str]:
        nonlocal critique_call_count, second_critique_stream
        if cmd.feature == "rag-critique":
            critique_call_count += 1
            if critique_call_count == 1:
                return _TrackingStream(
                    [
                        '{"answered": false, "missing": ["퇴직금 산정"], '
                        '"nextQuery": "퇴직금 산정 기준", "confidence": 0.4}'
                    ]
                )
            second_critique_stream = _TrackingStream(
                ['{"answered": ', 'true, "confidence": ', "0.9}"],
                on_first_token=mark_cancelled,
            )
            return second_critique_stream

        async def answer_gen() -> AsyncIterator[str]:
            yield "반복 답변 토큰입니다."

        return answer_gen()

    llm_gateway.stream.side_effect = stream_dispatch

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)

    async def capture_search(cmd: HybridSearchCommand) -> HybridSearchResult:
        captured_search_commands.append(cmd)
        return HybridSearchResult(
            query_embedding=[0.1, 0.2],
            chunks=[_make_chunk(f"doc-{len(captured_search_commands)}")],
        )

    hybrid_search.execute.side_effect = capture_search
    query_refiner = MagicMock(spec=QueryRefinerService)
    query_refiner.refine.return_value = "퇴직금 산정 기준"

    use_case = AgenticAskUseCase(
        hybrid_search=hybrid_search,
        llm_gateway=llm_gateway,
        get_active_prompt=_make_prompt_service(),
        critique_generator=CritiqueGeneratorService(llm_gateway),
        query_refiner=query_refiner,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        on_progress=lambda data: progress_events.append(data),
        query_rewriter=ConversationalQueryRewriter(llm_gateway),
    )

    async def check_cb() -> bool:
        return cancelled

    command = AgenticAskCommand(
        question="연차와 퇴직금 산정 기준",
        budget=IterationBudget.of(max_iterations=3, token_budget=2000, timeout_ms=5000),
        confidence_threshold=0.8,
        is_cancelled=check_cb,
    )

    _ = [item async for item in use_case.execute(command)]

    assert len(captured_search_commands) == 2
    assert all(cmd.is_cancelled is check_cb for cmd in captured_search_commands)
    assert second_critique_stream is not None
    assert second_critique_stream.closed is True
    assert second_critique_stream.pulled == ['{"answered": ']
    assert query_refiner.refine.call_count == 1
    iter2_critiquing = [
        ev
        for ev in progress_events
        if ev.get("iteration") == 2 and ev.get("phase") == "critiquing"
    ]
    assert len(iter2_critiquing) == 1


@pytest.mark.asyncio
async def test_ac5_none_is_cancelled_preserves_legacy_call_signatures() -> None:
    chunks = [_make_chunk("doc-1")]
    history = [{"role": "user", "content": "이전 질문"}]

    # 1. AskUseCase
    ask_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    ask_rewriter.is_follow_up.return_value = True
    ask_rewriter.rewrite.return_value = "재작성 질문"
    ask_search = AsyncMock(spec=HybridSearchUseCase)
    ask_search.execute.return_value = HybridSearchResult(query_embedding=[0.1], chunks=chunks)
    ask_critique = AsyncMock(spec=CritiqueGeneratorService)
    ask_critique.generate.return_value = Critique.of(True, [], "", 0.9)
    ask_gw = MagicMock(spec=LlmGatewayService)

    async def gen_answer(_cmd: GatewayCallCommand) -> AsyncIterator[str]:
        yield "답변"

    ask_gw.stream.side_effect = gen_answer
    llm_cache = AsyncMock()
    llm_cache.get.return_value = None
    semantic_cache = AsyncMock()
    semantic_cache.find_similar.return_value = None

    ask_uc = AskUseCase(
        llm_gateway=ask_gw,
        hybrid_search=ask_search,
        get_active_prompt=_make_prompt_service(),
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        settings=Settings(semantic_cache_enabled=False),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=AsyncMock(),
        query_rewriter=ask_rewriter,
        critique_generator=ask_critique,
    )
    _ = [
        item
        async for item in ask_uc.execute(
            AskCommand(question="그건 뭐야?", conversation_history=history, is_cancelled=None)
        )
    ]

    ask_rewriter.rewrite.assert_awaited_once_with("그건 뭐야?", history)
    ask_search.execute.assert_awaited_once_with(HybridSearchCommand("재작성 질문", 15, False))
    ask_critique.generate.assert_awaited_once_with("재작성 질문", "답변", chunks, "default")

    # 2. AgenticAskUseCase
    ag_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    ag_rewriter.is_follow_up.return_value = True
    ag_rewriter.rewrite.return_value = "에이전틱 재작성 질문"
    ag_search = AsyncMock(spec=HybridSearchUseCase)
    ag_search.execute.return_value = HybridSearchResult(query_embedding=[0.1], chunks=chunks)
    ag_critique = AsyncMock(spec=CritiqueGeneratorService)
    ag_critique.generate.return_value = Critique.of(True, [], "", 0.9)
    ag_gw = MagicMock(spec=LlmGatewayService)
    ag_gw.stream.side_effect = gen_answer

    ag_uc = AgenticAskUseCase(
        hybrid_search=ag_search,
        llm_gateway=ag_gw,
        get_active_prompt=_make_prompt_service(),
        critique_generator=ag_critique,
        query_refiner=MagicMock(spec=QueryRefinerService),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        query_rewriter=ag_rewriter,
    )
    _ = [
        item
        async for item in ag_uc.execute(
            AgenticAskCommand(
                question="그건 뭐야?",
                budget=IterationBudget.of(1, 1000, 5000),
                conversation_history=history,
                is_cancelled=None,
            )
        )
    ]

    ag_rewriter.rewrite.assert_awaited_once_with("그건 뭐야?", history)
    ag_search.execute.assert_awaited_once_with(
        HybridSearchCommand("에이전틱 재작성 질문", 5, False)
    )
    ag_critique.generate.assert_awaited_once_with(
        "에이전틱 재작성 질문", "답변", chunks, "default"
    )


# ---------------------------------------------------------------------------
# AC-6: is_cancelled=None 또는 콜백 예외(RuntimeError("redis timeout")) 시 Fail-Open
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["none", "sync_error", "async_error"])
async def test_ac6_none_or_failing_is_cancelled_is_fail_open_across_all_rag_services(
    mode: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def failing_sync() -> bool:
        raise RuntimeError("redis timeout")

    async def failing_async() -> bool:
        raise RuntimeError("redis timeout")

    callback = (
        None
        if mode == "none"
        else (failing_sync if mode == "sync_error" else failing_async)
    )

    llm_gateway = MagicMock(spec=LlmGatewayService)

    def stream_dispatch(cmd: GatewayCallCommand) -> _TrackingStream:
        if cmd.feature == "rag-query-rewrite":
            return _TrackingStream(["연차 휴가 ", "사용 규정"])
        if cmd.feature == "rag-hyde":
            return _TrackingStream(["연차 휴가는 ", "15일입니다."])
        if cmd.feature == "rag-query-decompose":
            return _TrackingStream(["- 연차 일수\n", "- 사용 기한"])
        return _TrackingStream(
            ['{"answered": true, "missing": [], "nextQuery": "", "confidence": 0.92}']
        )

    llm_gateway.stream.side_effect = stream_dispatch

    embedding_provider = AsyncMock()
    embedding_provider.embed.side_effect = [
        [[0.1, 0.2, 0.3]],
        [[0.4, 0.5, 0.6]],
    ]
    vector_store = AsyncMock()
    vector_store.find_similar.return_value = [_make_chunk("doc-1")]
    lexical_search = AsyncMock()
    lexical_search.search_by_text.return_value = [_make_chunk("doc-2")]
    reranker = AsyncMock()
    reranker.rerank.return_value = [_make_chunk("doc-1", score=0.99)]

    rewriter = ConversationalQueryRewriter(llm_gateway)
    hyde = HydeService(llm_gateway)
    decomposer = QueryDecomposer(llm_gateway)
    critique_service = CritiqueGeneratorService(llm_gateway)
    hybrid_search = HybridSearchUseCase(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        lexical_search=lexical_search,
        reranker=reranker,
        rrf_fusion=RrfFusionService(),
        hyde_service=hyde,
        query_decomposer=decomposer,
        settings=Settings(reranker_enabled=True),
    )

    with caplog.at_level(logging.WARNING):
        rewritten = await rewriter.rewrite(
            "그것 사용 규정",
            [{"role": "user", "content": "연차 휴가"}],
            is_cancelled=callback,
        )
        search_result = await hybrid_search.execute(
            HybridSearchCommand(
                question="연차 휴가 그리고 사용 기한",
                use_hyde=True,
                is_cancelled=callback,
            )
        )
        critique = await critique_service.generate(
            rewritten,
            "연차 휴가는 15일입니다.",
            search_result.chunks,
            is_cancelled=callback,
        )

    assert rewritten == "연차 휴가 사용 규정"
    assert [c.metadata.document_id for c in search_result.chunks] == ["doc-1"]
    reranker.rerank.assert_awaited_once()
    assert critique.get_confidence() == 0.92
    assert critique.is_satisfied(0.9) is True

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    if mode == "none":
        assert warnings == []
    else:
        assert any("취소 여부 확인 실패" in msg for msg in warnings)


# ---------------------------------------------------------------------------
# AC-7: asyncio.CancelledError 전파 및 finally 구간 aclose() 정리 보장
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac7_cancelled_error_propagates_and_closes_streams_in_helpers() -> None:
    async def cancelling_cb() -> bool:
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await is_cancelled_requested(cancelling_cb, context="QA")

    async_stream = _TrackingStream(["t1", "t2"])
    with pytest.raises(asyncio.CancelledError):
        await collect_stream_with_cancel(async_stream, is_cancelled=cancelling_cb, context="QA")
    assert async_stream.closed is True

    sync_close_stream = _SyncCloseTrackingStream(["t1", "t2"])
    with pytest.raises(asyncio.CancelledError):
        await collect_stream_with_cancel(
            sync_close_stream, is_cancelled=cancelling_cb, context="QA"
        )
    assert sync_close_stream.closed is True


@pytest.mark.asyncio
async def test_ac7_cancelled_error_propagates_and_closes_streams_across_use_cases() -> None:
    # 1. HybridSearchUseCase Step 1 (HydeService 스트림 도중 CancelledError)
    hyde_calls = 0

    async def cancel_on_hyde_token() -> bool:
        nonlocal hyde_calls
        hyde_calls += 1
        # 1: HybridSearchUseCase 진입, 2: HydeService 호출 전, 3: 첫 토큰 수신 직후
        if hyde_calls >= 3:
            raise asyncio.CancelledError()
        return False

    hyde_stream = _TrackingStream(["가설1", "가설2"])
    gw_hyde = MagicMock(spec=LlmGatewayService)
    gw_hyde.stream.return_value = hyde_stream
    embedding_provider = AsyncMock()
    embedding_provider.embed.return_value = [[0.1, 0.2]]
    query_decomposer = MagicMock(spec=QueryDecomposer)
    query_decomposer.should_decompose.return_value = False
    query_decomposer.decompose = AsyncMock()

    hybrid_uc = HybridSearchUseCase(
        embedding_provider=embedding_provider,
        vector_store=AsyncMock(),
        lexical_search=AsyncMock(),
        reranker=AsyncMock(),
        rrf_fusion=RrfFusionService(),
        hyde_service=HydeService(gw_hyde),
        query_decomposer=query_decomposer,
        settings=Settings(reranker_enabled=False),
    )

    with pytest.raises(asyncio.CancelledError):
        await hybrid_uc.execute(
            HybridSearchCommand(
                question="연차 휴가 사용 규정",
                use_hyde=True,
                is_cancelled=cancel_on_hyde_token,
            )
        )
    assert hyde_stream.closed is True

    # 2. AskUseCase._compute_critique_meta (CritiqueGeneratorService 스트림 도중 CancelledError)
    critique_calls = 0

    async def cancel_on_critique_token() -> bool:
        nonlocal critique_calls
        critique_calls += 1
        if critique_calls >= 2:
            raise asyncio.CancelledError()
        return False

    critique_stream_ask = _TrackingStream(['{"answered": ', "true}"])
    gw_ask = MagicMock(spec=LlmGatewayService)
    gw_ask.stream.return_value = critique_stream_ask

    ask_uc = AskUseCase(
        llm_gateway=gw_ask,
        hybrid_search=AsyncMock(spec=HybridSearchUseCase),
        get_active_prompt=_make_prompt_service(),
        llm_cache=AsyncMock(),
        semantic_cache=AsyncMock(),
        settings=Settings(semantic_cache_enabled=False),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=AsyncMock(),
        query_rewriter=AsyncMock(spec=ConversationalQueryRewriter),
        critique_generator=CritiqueGeneratorService(gw_ask),
    )

    with pytest.raises(asyncio.CancelledError):
        await ask_uc._compute_critique_meta(
            "질문",
            "답변",
            [_make_chunk()],
            "default",
            is_cancelled=cancel_on_critique_token,
        )
    assert critique_stream_ask.closed is True

    # 3. AgenticAskUseCase 비평 스트림 도중 CancelledError 전파 + 스트림 정리
    raise_in_critique = False

    async def cancel_during_agentic_critique() -> bool:
        if raise_in_critique:
            raise asyncio.CancelledError()
        return False

    def trigger_raise() -> None:
        nonlocal raise_in_critique
        raise_in_critique = True

    critique_stream_agentic = _TrackingStream(
        ['{"answered": ', "true}"], on_first_token=trigger_raise
    )
    gw_agentic = MagicMock(spec=LlmGatewayService)

    def agentic_dispatch(cmd: GatewayCallCommand) -> AsyncIterator[str]:
        if cmd.feature == "rag-critique":
            return critique_stream_agentic

        async def answer_gen() -> AsyncIterator[str]:
            yield "에이전틱 답변"

        return answer_gen()

    gw_agentic.stream.side_effect = agentic_dispatch
    ag_search = AsyncMock(spec=HybridSearchUseCase)
    ag_search.execute.return_value = HybridSearchResult(
        query_embedding=[0.1], chunks=[_make_chunk()]
    )

    agentic_uc = AgenticAskUseCase(
        hybrid_search=ag_search,
        llm_gateway=gw_agentic,
        get_active_prompt=_make_prompt_service(),
        critique_generator=CritiqueGeneratorService(gw_agentic),
        query_refiner=MagicMock(spec=QueryRefinerService),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    with pytest.raises(asyncio.CancelledError):
        _ = [
            item
            async for item in agentic_uc.execute(
                AgenticAskCommand(
                    question="복합 질문",
                    budget=IterationBudget.of(2, 1000, 5000),
                    is_cancelled=cancel_during_agentic_critique,
                )
            )
        ]
    assert critique_stream_agentic.closed is True
