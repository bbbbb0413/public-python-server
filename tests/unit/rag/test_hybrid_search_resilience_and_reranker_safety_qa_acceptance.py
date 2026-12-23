"""SPEC-141 QA 수용 기준 검증 테스트:
하이브리드 검색 멀티 쿼리 부분 실패 격리, 빈 후보 리랭커 미호출 및 리랭커 예외 폴백,
HttpRerankerAdapter 명시적 타임아웃·클라이언트 수명주기·응답 방어 파싱,
RagComposition/lifespan 종료 정리 검증.
"""

import asyncio
import json
import logging
import math
from contextlib import ExitStack
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI
from motor.motor_asyncio import AsyncIOMotorDatabase
from redis.asyncio import Redis

from ai_service.core.config import Settings
from ai_service.knowledge.repository import QdrantVectorAdapter
from ai_service.knowledge.schemas import SimilaritySearchResult, VectorDocumentMetadata
from ai_service.main import lifespan
from ai_service.rag.application.command.hybrid_search_command import HybridSearchCommand
from ai_service.rag.application.hybrid_search_use_case import HybridSearchUseCase
from ai_service.rag.application.hyde_service import HydeService
from ai_service.rag.application.query_decomposer_service import QueryDecomposer
from ai_service.rag.application.rrf_fusion_service import RrfFusionService
from ai_service.rag.infrastructure.search.http_reranker_adapter import (
    DEFAULT_RERANKER_TIMEOUT_SECONDS,
    HttpRerankerAdapter,
)
from ai_service.rag.infrastructure.search.qdrant_text_search_adapter import (
    QdrantTextSearchAdapter,
)
from ai_service.rag.rag_composition import build_rag_composition


def _make_chunk(
    document_id: str,
    chunk_index: int = 0,
    *,
    score: float = 0.8,
    text: str | None = None,
    parent_text: str | None = None,
) -> SimilaritySearchResult:
    return SimilaritySearchResult(
        text=text or f"chunk-{document_id}-{chunk_index}",
        score=score,
        metadata=VectorDocumentMetadata(
            document_id=document_id,
            file_name=f"{document_id}.txt",
            chunk_index=chunk_index,
            parent_text=parent_text,
        ),
    )


def _make_use_case(
    *,
    vector_store: AsyncMock | None = None,
    lexical_search: AsyncMock | None = None,
    embedding_provider: AsyncMock | None = None,
    reranker: Any = None,
    hyde_service: AsyncMock | None = None,
    query_decomposer: AsyncMock | None = None,
    reranker_enabled: bool = False,
    reranker_top_n: int | None = None,
) -> tuple[HybridSearchUseCase, dict[str, Any]]:
    vs = vector_store or AsyncMock(spec=QdrantVectorAdapter)
    if vector_store is None:
        vs.find_similar.return_value = [_make_chunk("doc-vec", 0, score=0.9)]

    lex = lexical_search or AsyncMock(spec=QdrantTextSearchAdapter)
    if lexical_search is None:
        lex.search_by_text.return_value = [_make_chunk("doc-lex", 0, score=0.7)]

    emb = embedding_provider or AsyncMock()
    if embedding_provider is None:
        emb.embed.return_value = [[0.1, 0.2, 0.3]]

    rr = reranker if reranker is not None else AsyncMock()

    hyde = hyde_service or AsyncMock(spec=HydeService)
    if hyde_service is None:
        hyde.generate_hypothetical_document.return_value = None

    decomposer = query_decomposer or AsyncMock(spec=QueryDecomposer)
    if query_decomposer is None:
        decomposer.should_decompose.return_value = False
        decomposer.decompose.return_value = []

    settings = Settings(
        reranker_enabled=reranker_enabled,
        reranker_top_n=reranker_top_n,
    )
    use_case = HybridSearchUseCase(
        embedding_provider=emb,
        vector_store=vs,
        lexical_search=lex,
        reranker=rr,
        rrf_fusion=RrfFusionService(),
        hyde_service=hyde,
        query_decomposer=decomposer,
        settings=settings,
    )
    deps: dict[str, Any] = {
        "vector_store": vs,
        "lexical_search": lex,
        "embedding_provider": emb,
        "reranker": rr,
        "hyde_service": hyde,
        "query_decomposer": decomposer,
    }
    return use_case, deps


class TestHybridSearchResilienceQaAcceptance:
    async def test_ac1_렉시컬_타임아웃_시_메인_벡터로_RRF_완료하고_원문_미포함_경고를_기록한다(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret_query = "민감 질문 원문-SPEC141-SECRET"
        use_case, deps = _make_use_case()
        deps["vector_store"].find_similar.return_value = [_make_chunk("doc-only-vec", 0, score=0.9)]
        deps["lexical_search"].search_by_text.side_effect = TimeoutError("lexical timeout")

        with caplog.at_level(logging.WARNING):
            result = await use_case.execute(HybridSearchCommand(question=secret_query))

        assert [c.metadata.document_id for c in result.chunks] == ["doc-only-vec"]
        warnings_list = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings_list) == 1
        assert "lexical" in warnings_list[0].getMessage()
        assert secret_query not in warnings_list[0].getMessage()
        assert warnings_list[0].exc_info is not None

    @pytest.mark.parametrize("failing_stage", ["hyde_vector", "sub_lexical"])
    async def test_ac1_HyDE_또는_서브쿼리_타임아웃_시_나머지로_RRF_순위를_정상_계산한다(
        self, failing_stage: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret_query = "비밀 복합 질문 원문-QA-777"
        sub_query = "비밀 서브 질문 원문-SUB-888"
        use_case, deps = _make_use_case()
        deps["hyde_service"].generate_hypothetical_document.return_value = "가설 문서"
        deps["embedding_provider"].embed.side_effect = [
            [[0.1, 0.2, 0.3]],
            [[0.4, 0.5, 0.6]],
        ]
        deps["query_decomposer"].should_decompose.return_value = True
        deps["query_decomposer"].decompose.return_value = [sub_query]

        shared_doc = _make_chunk("doc-shared", 0, score=0.85)
        vec_only = _make_chunk("doc-vec-only", 0, score=0.95)
        lex_only = _make_chunk("doc-lex-only", 0, score=0.8)

        if failing_stage == "hyde_vector":
            deps["vector_store"].find_similar.side_effect = [
                [vec_only, shared_doc],
                TimeoutError("hyde vector timeout"),
            ]
            deps["lexical_search"].search_by_text.side_effect = [
                [shared_doc, lex_only],
                [shared_doc],
            ]
        else:
            deps["vector_store"].find_similar.side_effect = [
                [vec_only, shared_doc],
                [shared_doc],
            ]
            deps["lexical_search"].search_by_text.side_effect = [
                [shared_doc, lex_only],
                TimeoutError("sub lexical timeout"),
            ]

        with caplog.at_level(logging.WARNING):
            result = await use_case.execute(
                HybridSearchCommand(question=secret_query, use_hyde=True)
            )

        # doc-shared가 3개 성공 검색 목록에 모두 등장해 RRF 최상위가 되어야 한다.
        assert result.chunks[0].metadata.document_id == "doc-shared"
        assert {c.metadata.document_id for c in result.chunks} == {
            "doc-shared",
            "doc-vec-only",
            "doc-lex-only",
        }
        warnings_list = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings_list) == 1
        msg = warnings_list[0].getMessage()
        assert failing_stage in msg
        assert secret_query not in msg
        assert sub_query not in msg
        assert warnings_list[0].exc_info is not None

    async def test_ac2_모든_Step2_검색_실패_시_첫_예외를_재전파하고_리랭커를_호출하지_않는다(
        self,
    ) -> None:
        use_case, deps = _make_use_case(reranker_enabled=True)
        deps["vector_store"].find_similar.side_effect = ConnectionError("qdrant vector down")
        deps["lexical_search"].search_by_text.side_effect = ConnectionError("qdrant lexical down")

        with pytest.raises(ConnectionError, match="qdrant vector down"):
            await use_case.execute(HybridSearchCommand(question="질문"))

        deps["reranker"].rerank.assert_not_called()

    async def test_ac3_Step2_예외와_CancelledError_혼재_시_경고_없이_즉시_전파한다(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        use_case, deps = _make_use_case()
        deps["vector_store"].find_similar.side_effect = TimeoutError("vector timeout")
        deps["lexical_search"].search_by_text.side_effect = asyncio.CancelledError()

        with caplog.at_level(logging.WARNING):
            with pytest.raises(asyncio.CancelledError):
                await use_case.execute(HybridSearchCommand(question="취소 테스트"))

        assert not [r for r in caplog.records if r.levelno == logging.WARNING]

    @pytest.mark.parametrize("cancel_stage", ["hyde_vector", "sub_lexical"])
    async def test_ac3_Step2_HyDE_또는_서브쿼리_CancelledError도_삼키지_않고_전파한다(
        self, cancel_stage: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        use_case, deps = _make_use_case()
        deps["hyde_service"].generate_hypothetical_document.return_value = "가설 문서"
        deps["embedding_provider"].embed.side_effect = [
            [[0.1, 0.2, 0.3]],
            [[0.4, 0.5, 0.6]],
        ]
        deps["query_decomposer"].should_decompose.return_value = True
        deps["query_decomposer"].decompose.return_value = ["서브 질문"]

        if cancel_stage == "hyde_vector":
            deps["vector_store"].find_similar.side_effect = [
                [_make_chunk("doc-1")],
                asyncio.CancelledError(),
            ]
            deps["lexical_search"].search_by_text.side_effect = [
                [_make_chunk("doc-2")],
                [_make_chunk("doc-3")],
            ]
        else:
            deps["vector_store"].find_similar.side_effect = [
                [_make_chunk("doc-1")],
                [_make_chunk("doc-4")],
            ]
            deps["lexical_search"].search_by_text.side_effect = [
                [_make_chunk("doc-2")],
                asyncio.CancelledError(),
            ]

        with caplog.at_level(logging.WARNING):
            with pytest.raises(asyncio.CancelledError):
                await use_case.execute(HybridSearchCommand(question="질문", use_hyde=True))

        assert not [r for r in caplog.records if r.levelno == logging.WARNING]

    async def test_ac3_Step4_리랭커_CancelledError는_경고로_삼키지_않고_전파한다(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        use_case, deps = _make_use_case(reranker_enabled=True)
        deps["reranker"].rerank.side_effect = asyncio.CancelledError()

        with caplog.at_level(logging.WARNING):
            with pytest.raises(asyncio.CancelledError):
                await use_case.execute(HybridSearchCommand(question="질문"))

        assert not [r for r in caplog.records if r.levelno == logging.WARNING]

    async def test_ac4_부분_검색_실패와_빈_검색_결과가_겹쳐도_후보가_비면_리랭커를_호출하지_않는다(
        self,
    ) -> None:
        use_case, deps = _make_use_case(reranker_enabled=True)
        deps["vector_store"].find_similar.return_value = []
        deps["lexical_search"].search_by_text.side_effect = TimeoutError("lexical timeout")

        result = await use_case.execute(HybridSearchCommand(question="매칭 없음"))

        assert result.chunks == []
        deps["reranker"].rerank.assert_not_called()

    async def test_ac4_리랭커_예외_시_top_n_슬라이스_문서_중복_제거_결과로_폴백한다(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret_query = "민감 리랭커 폴백 질문-999"
        use_case, deps = _make_use_case(reranker_enabled=True, reranker_top_n=2)
        deps["vector_store"].find_similar.return_value = [
            _make_chunk("doc-1", 0, score=0.95),
            _make_chunk("doc-1", 1, score=0.90),
            _make_chunk("doc-2", 0, score=0.80),
            _make_chunk("doc-3", 0, score=0.70),
        ]
        deps["lexical_search"].search_by_text.return_value = []
        deps["reranker"].rerank.side_effect = RuntimeError("reranker exploded")

        with caplog.at_level(logging.WARNING):
            result = await use_case.execute(HybridSearchCommand(question=secret_query))

        # candidates[:2]는 doc-1(0), doc-1(1)이고 문서 중복 제거 후 doc-1 1건만 남는다.
        assert [(c.metadata.document_id, c.metadata.chunk_index) for c in result.chunks] == [
            ("doc-1", 0)
        ]
        warnings_list = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings_list) == 1
        assert secret_query not in warnings_list[0].getMessage()
        assert warnings_list[0].exc_info is not None


class TestHttpRerankerAdapterQaAcceptance:
    @pytest.mark.parametrize("api_url", ["https://reranker.example.com/rerank", None])
    @pytest.mark.parametrize(
        ("chunks", "top_n"),
        [
            ([], 5),
            ([_make_chunk("doc-0")], 0),
            ([_make_chunk("doc-0")], -3),
        ],
    )
    async def test_ac5_빈_chunks_또는_top_n_0_이하이면_요청과_경고_없이_빈_리스트를_반환한다(
        self,
        api_url: str | None,
        chunks: list[SimilaritySearchResult],
        top_n: int,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        adapter = HttpRerankerAdapter(api_url, "api-key")

        with caplog.at_level(logging.WARNING):
            result = await adapter.rerank("질문", chunks, top_n=top_n)

        assert result == []
        assert adapter._owned_client is None
        assert not caplog.records

    async def test_ac6_실제_httpx_MockTransport로_비정상_항목과_중복_인덱스를_안전하게_필터링한다(
        self,
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            assert body["query"] == "질문"
            assert body["top_n"] == 2
            raw_json = (
                '{"results": ['
                '{"index": -1, "relevance_score": 0.99},'
                '{"index": 99, "relevance_score": 0.99},'
                '{"index": true, "relevance_score": 0.99},'
                '{"index": 0.0, "relevance_score": 0.99},'
                '{"index": 0, "relevance_score": NaN},'
                '{"index": 0, "relevance_score": "0.98"},'
                '{"index": 0},'
                '{"relevance_score": 0.97},'
                '{"index": 0, "relevance_score": 0.4},'
                '{"index": 0, "relevance_score": 0.9},'
                '{"index": 2, "relevance_score": 0.75},'
                '{"index": 1, "relevance_score": 0.5}'
                "]}"
            )
            return httpx.Response(
                200,
                content=raw_json.encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            adapter = HttpRerankerAdapter(
                "https://reranker.example.com/rerank",
                "key",
                http_client=client,
            )
            chunks = [_make_chunk("doc-0"), _make_chunk("doc-1"), _make_chunk("doc-2")]

            result = await adapter.rerank("질문", chunks, top_n=2)

        assert len(result) == 2
        assert [(c.metadata.document_id, c.score) for c in result] == [
            ("doc-0", 0.9),
            ("doc-2", 0.75),
        ]
        assert all(isinstance(c.score, float) and math.isfinite(c.score) for c in result)
        json.dumps([c.score for c in result], allow_nan=False)

    async def test_ac6_음수_유한_점수와_0점_중복_인덱스도_최고_점수로_정상_유지한다(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 0, "relevance_score": -0.5},
                        {"index": 0, "relevance_score": -0.2},
                        {"index": 1, "relevance_score": -1.0},
                        {"index": 1, "relevance_score": 0},
                    ]
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            adapter = HttpRerankerAdapter(
                "https://reranker.example.com/rerank",
                None,
                http_client=client,
            )
            chunks = [_make_chunk("doc-0"), _make_chunk("doc-1")]

            result = await adapter.rerank("질문", chunks, top_n=2)

        assert [(c.metadata.document_id, c.score) for c in result] == [
            ("doc-1", 0.0),
            ("doc-0", -0.2),
        ]

    @pytest.mark.parametrize(
        "scenario",
        [
            "empty_results",
            "all_invalid_items",
            "http_400",
            "http_429",
            "http_503",
            "timeout_exception",
        ],
    )
    async def test_ac7_MockTransport로_비정상_응답_및_오류_시_경고_후_원본_순서로_폴백한다(
        self, scenario: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            if scenario == "empty_results":
                return httpx.Response(200, json={"results": []})
            if scenario == "all_invalid_items":
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {"index": -1, "relevance_score": 0.9},
                            {"index": True, "relevance_score": 0.8},
                            {"index": 0, "relevance_score": None},
                        ]
                    },
                )
            if scenario == "http_400":
                return httpx.Response(400, json={"error": "bad request"})
            if scenario == "http_429":
                return httpx.Response(429, json={"error": "rate limited"})
            if scenario == "http_503":
                return httpx.Response(503, json={"error": "service unavailable"})
            raise httpx.TimeoutException("request timed out")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            adapter = HttpRerankerAdapter(
                "https://reranker.example.com/rerank",
                None,
                http_client=client,
            )
            chunks = [_make_chunk("doc-0"), _make_chunk("doc-1"), _make_chunk("doc-2")]

            with caplog.at_level(logging.WARNING):
                result = await adapter.rerank("질문", chunks, top_n=2)

        assert result == chunks[:2]
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    async def test_ac7_CancelledError는_경고_없이_전파한다(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            raise asyncio.CancelledError()

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            adapter = HttpRerankerAdapter(
                "https://reranker.example.com/rerank",
                None,
                http_client=client,
            )

            with caplog.at_level(logging.WARNING):
                with pytest.raises(asyncio.CancelledError):
                    await adapter.rerank("질문", [_make_chunk("doc-0")], top_n=1)

        assert not [r for r in caplog.records if r.levelno == logging.WARNING]

    async def test_ac8_내부_클라이언트_2회_재사용_후_aclose로_닫히고_재호출_시_안전하게_재생성된다(
        self,
    ) -> None:
        created_clients: list[httpx.AsyncClient] = []
        original_async_client = httpx.AsyncClient

        def transport_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"results": [{"index": 0, "relevance_score": 0.88}]},
            )

        def client_factory(*, timeout: httpx.Timeout) -> httpx.AsyncClient:
            client = original_async_client(
                timeout=timeout,
                transport=httpx.MockTransport(transport_handler),
            )
            created_clients.append(client)
            return client

        with patch(
            "ai_service.rag.infrastructure.search.http_reranker_adapter.httpx.AsyncClient",
            side_effect=client_factory,
        ):
            adapter = HttpRerankerAdapter("https://reranker.example.com/rerank", None)
            chunks = [_make_chunk("doc-0")]

            await adapter.rerank("질문 1", chunks, top_n=1)
            await adapter.rerank("질문 2", chunks, top_n=1)

            assert len(created_clients) == 1
            first_client = created_clients[0]
            assert first_client.timeout == httpx.Timeout(DEFAULT_RERANKER_TIMEOUT_SECONDS)
            assert first_client.is_closed is False

            await adapter.aclose()
            assert first_client.is_closed is True
            assert adapter._owned_client is None

            # aclose 이후 재호출하면 새 내부 클라이언트를 안전하게 재생성한다.
            await adapter.rerank("질문 3", chunks, top_n=1)
            assert len(created_clients) == 2
            second_client = created_clients[1]
            assert second_client is not first_client
            assert second_client.is_closed is False

            await adapter.aclose()
            assert second_client.is_closed is True

    async def test_ac8_외부_주입_실제_AsyncClient는_aclose로_닫히지_않는다(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"results": [{"index": 0, "relevance_score": 0.77}]},
            )

        external_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            adapter = HttpRerankerAdapter(
                "https://reranker.example.com/rerank",
                None,
                http_client=external_client,
            )
            await adapter.rerank("질문 1", [_make_chunk("doc-0")], top_n=1)
            await adapter.rerank("질문 2", [_make_chunk("doc-0")], top_n=1)
            await adapter.aclose()

            assert external_client.is_closed is False
        finally:
            await external_client.aclose()


class TestCompositionLifespanAndIntegrationQaAcceptance:
    async def test_ac8_build_rag_composition은_검색유스케이스와_구성에_동일_reranker를_연결한다(
        self,
    ) -> None:
        settings = Settings(
            node_env="test",
            qdrant_url="http://localhost:6333",
            qdrant_api_key="key",
            embedding_dimension=1536,
            reranker_api_url="https://reranker.example.com/rerank",
            reranker_api_key="reranker-key",
        )
        mongo_db_mock = MagicMock(spec=AsyncIOMotorDatabase)
        mongo_db_mock.__getitem__.return_value = MagicMock()
        redis_mock = MagicMock(spec=Redis)
        redis_cb_mock = MagicMock(spec=Redis)

        patches = [
            "build_llm_provider",
            "build_embedding_provider",
            "CircuitBreakerAdapter",
            "LlmCostLogRepository",
            "CostTrackingService",
            "LlmRoutingService",
            "LangSmithTracingService",
            "LlmGatewayService",
            "PromptTemplateRepository",
            "PromptService",
            "AsyncQdrantClient",
            "QdrantVectorAdapter",
            "QdrantTextSearchAdapter",
            "HydeService",
            "RrfFusionService",
            "QueryDecomposer",
            "HybridSearchUseCase",
            "RedisLlmCacheAdapter",
            "RedisSemanticCacheAdapter",
            "ConversationSessionRepository",
            "BookmarkRepository",
            "ConversationalQueryRewriter",
            "CritiqueGeneratorService",
            "QueryRefinerService",
            "AskUseCase",
            "AgenticAskUseCase",
            "RagasEvaluationRepository",
            "RagasEvalService",
        ]

        with ExitStack() as stack:
            mocks = {
                name: stack.enter_context(patch(f"ai_service.rag.rag_composition.{name}"))
                for name in patches
            }
            mocks["QdrantVectorAdapter"].return_value = AsyncMock()
            mocks["RedisSemanticCacheAdapter"].return_value = AsyncMock()
            mocks["ConversationSessionRepository"].return_value = AsyncMock()
            mocks["BookmarkRepository"].return_value = AsyncMock()

            composition = await build_rag_composition(
                settings, mongo_db_mock, redis_mock, redis_cb_mock
            )

            assert isinstance(composition.reranker, HttpRerankerAdapter)
            hybrid_search_args = mocks["HybridSearchUseCase"].call_args.args
            assert hybrid_search_args[3] is composition.reranker

    @pytest.mark.parametrize("reranker_mode", ["with_aclose_on_exception", "none_reranker"])
    async def test_ac8_lifespan_예외_종료_및_reranker_None_경계에서도_안전하게_정리한다(
        self, reranker_mode: str
    ) -> None:
        mock_settings = Settings(
            node_env="test",
            qdrant_url="http://localhost:6333",
            qdrant_api_key="key",
            embedding_dimension=1536,
        )
        mock_mongo_client = MagicMock()
        mock_mongo_client.__getitem__.return_value = MagicMock()
        mock_redis_client = AsyncMock()
        mock_redis_cb_client = AsyncMock()
        mock_ask_consumer = AsyncMock()
        mock_ingest_consumer = AsyncMock()
        mock_knowledge_composition = MagicMock()

        mock_reranker: MagicMock | None
        if reranker_mode == "with_aclose_on_exception":
            mock_reranker = MagicMock()
            mock_reranker.aclose = AsyncMock()
        else:
            mock_reranker = None

        mock_rag_composition = MagicMock()
        mock_rag_composition.llm_cache = MagicMock()
        mock_rag_composition.semantic_cache = MagicMock()
        mock_rag_composition.reranker = mock_reranker

        with (
            patch("ai_service.main.get_settings", return_value=mock_settings),
            patch("ai_service.main.AsyncIOMotorClient", return_value=mock_mongo_client),
            patch(
                "ai_service.main.Redis",
                side_effect=[mock_redis_client, mock_redis_cb_client],
            ),
            patch(
                "ai_service.main.build_rag_composition",
                AsyncMock(return_value=mock_rag_composition),
            ),
            patch(
                "ai_service.main.AskRequestedConsumer",
                return_value=mock_ask_consumer,
            ),
            patch(
                "ai_service.main.build_knowledge_composition",
                AsyncMock(return_value=mock_knowledge_composition),
            ),
            patch(
                "ai_service.main.IngestRequestedConsumer",
                return_value=mock_ingest_consumer,
            ),
        ):
            test_app = FastAPI()
            if reranker_mode == "with_aclose_on_exception":
                with pytest.raises(RuntimeError, match="app crash"):
                    async with lifespan(test_app):
                        raise RuntimeError("app crash")
            else:
                async with lifespan(test_app):
                    pass

        if mock_reranker is not None:
            mock_reranker.aclose.assert_awaited_once()
        mock_mongo_client.close.assert_called_once()
        mock_redis_client.aclose.assert_awaited_once()
        mock_redis_cb_client.aclose.assert_awaited_once()

    async def test_결합_부분_실패와_리랭커_비정상_응답_혼재_시에도_정상_출처를_반환한다(
        self,
    ) -> None:
        request_count = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal request_count
            request_count += 1
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 99, "relevance_score": 1.0},
                        {"index": 0, "relevance_score": 0.3},
                        {"index": 0, "relevance_score": 0.91},
                        {"index": 1, "relevance_score": 0.65},
                    ]
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            real_reranker = HttpRerankerAdapter(
                "https://reranker.example.com/rerank",
                "key",
                http_client=client,
            )
            use_case, deps = _make_use_case(
                reranker=real_reranker,
                reranker_enabled=True,
                reranker_top_n=2,
            )
            deps["vector_store"].find_similar.return_value = [
                _make_chunk("doc-a", 0, score=0.9),
                _make_chunk("doc-b", 0, score=0.8),
            ]
            deps["lexical_search"].search_by_text.side_effect = TimeoutError("lexical down")

            result = await use_case.execute(HybridSearchCommand(question="결합 테스트 질문"))

        assert request_count == 1
        assert [(c.metadata.document_id, c.score) for c in result.chunks] == [
            ("doc-a", 0.91),
            ("doc-b", 0.65),
        ]
        json.dumps([c.score for c in result.chunks], allow_nan=False)

    async def test_결합_빈_검색_결과이면_실제_HttpRerankerAdapter로_HTTP_요청이_없다(
        self,
    ) -> None:
        request_count = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal request_count
            request_count += 1
            return httpx.Response(500, json={"error": "should not be called"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            real_reranker = HttpRerankerAdapter(
                "https://reranker.example.com/rerank",
                "key",
                http_client=client,
            )
            use_case, deps = _make_use_case(
                reranker=real_reranker,
                reranker_enabled=True,
            )
            deps["vector_store"].find_similar.return_value = []
            deps["lexical_search"].search_by_text.return_value = []

            result = await use_case.execute(HybridSearchCommand(question="빈 결과 질문"))

        assert result.chunks == []
        assert request_count == 0
