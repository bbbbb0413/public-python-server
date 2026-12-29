from contextlib import ExitStack
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from motor.motor_asyncio import AsyncIOMotorDatabase
from redis.asyncio import Redis

from ai_service.core.config import Settings
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.rag.application.critique_generator_service import CritiqueGeneratorService
from ai_service.rag.rag_composition import build_rag_composition


@pytest.mark.asyncio
async def test_build_rag_composition_injects_critique_generator_into_ask_use_case():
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
        "HttpRerankerAdapter",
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

        mock_vector_adapter = AsyncMock()
        mocks["QdrantVectorAdapter"].return_value = mock_vector_adapter

        mock_semantic_cache = AsyncMock()
        mocks["RedisSemanticCacheAdapter"].return_value = mock_semantic_cache

        mock_session_repo = AsyncMock()
        mocks["ConversationSessionRepository"].return_value = mock_session_repo

        mock_bookmark_repo = AsyncMock()
        mocks["BookmarkRepository"].return_value = mock_bookmark_repo

        sentinel_llm_provider = MagicMock(name="raw_llm_provider")
        mocks["build_llm_provider"].return_value = sentinel_llm_provider

        sentinel_llm_gateway = MagicMock(spec=LlmGatewayService, name="llm_gateway_service")
        mocks["LlmGatewayService"].return_value = sentinel_llm_gateway

        sentinel_critique_generator = MagicMock(spec=CritiqueGeneratorService)
        mocks["CritiqueGeneratorService"].return_value = sentinel_critique_generator

        sentinel_llm_cache = MagicMock()
        mocks["RedisLlmCacheAdapter"].return_value = sentinel_llm_cache

        sentinel_reranker = MagicMock(name="http_reranker_adapter")
        mocks["HttpRerankerAdapter"].return_value = sentinel_reranker

        composition = await build_rag_composition(
            settings, mongo_db_mock, redis_mock, redis_cb_mock
        )

        # AskUseCase 인스턴스화 시 critique_generator가 주입되었는지 검증
        mock_ask_use_case_cls = mocks["AskUseCase"]
        mock_ask_use_case_cls.assert_called_once()
        _, kwargs = mock_ask_use_case_cls.call_args
        assert kwargs.get("critique_generator") is sentinel_critique_generator
        assert composition.llm_cache is sentinel_llm_cache
        assert composition.semantic_cache is mock_semantic_cache
        assert composition.reranker is sentinel_reranker

        # 보조 LLM 서비스 3종이 raw llm_provider가 아닌 LlmGatewayService를 주입받는지 검증
        for service_name in ("HydeService", "QueryDecomposer", "ConversationalQueryRewriter"):
            mock_cls = mocks[service_name]
            mock_cls.assert_called_once_with(sentinel_llm_gateway)
            assert mock_cls.call_args.args[0] is not sentinel_llm_provider

        # RagasEvalService가 공용 LlmGatewayService를 주입받는지 검증
        mock_ragas_eval_cls = mocks["RagasEvalService"]
        mock_ragas_eval_cls.assert_called_once()
        _, ragas_kwargs = mock_ragas_eval_cls.call_args
        assert ragas_kwargs.get("llm_gateway") is sentinel_llm_gateway
        assert composition.llm_gateway_service is sentinel_llm_gateway


@pytest.mark.asyncio
async def test_build_rag_composition_exposes_real_llm_gateway_service_instance():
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

    patches = [
        "build_llm_provider",
        "build_embedding_provider",
        "CircuitBreakerAdapter",
        "LlmCostLogRepository",
        "CostTrackingService",
        "LlmRoutingService",
        "LangSmithTracingService",
        "PromptTemplateRepository",
        "PromptService",
        "AsyncQdrantClient",
        "QdrantVectorAdapter",
        "QdrantTextSearchAdapter",
        "HttpRerankerAdapter",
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

        assert isinstance(composition.llm_gateway_service, LlmGatewayService)


@pytest.mark.asyncio
async def test_lifespan_closes_reranker_on_shutdown_and_isolates_errors():
    from fastapi import FastAPI

    from ai_service.main import lifespan

    mock_settings = Settings(
        node_env="test",
        qdrant_url="http://localhost:6333",
        qdrant_api_key="key",
        embedding_dimension=1536,
    )

    for raise_on_aclose in (False, True):
        mock_mongo_client = MagicMock()
        mock_mongo_client.__getitem__.return_value = MagicMock()
        mock_redis_client = AsyncMock()
        mock_redis_cb_client = AsyncMock()

        mock_reranker = MagicMock()
        mock_reranker.aclose = AsyncMock(
            side_effect=RuntimeError("aclose failure") if raise_on_aclose else None
        )
        mock_rag_composition = MagicMock()
        mock_rag_composition.llm_cache = MagicMock()
        mock_rag_composition.semantic_cache = MagicMock()
        mock_rag_composition.reranker = mock_reranker

        mock_ask_consumer = AsyncMock()
        mock_ingest_consumer = AsyncMock()
        mock_knowledge_composition = MagicMock()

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
            async with lifespan(test_app):
                pass

        mock_ask_consumer.stop.assert_awaited_once()
        mock_ingest_consumer.stop.assert_awaited_once()
        mock_reranker.aclose.assert_awaited_once()
        mock_mongo_client.close.assert_called_once()
        mock_redis_client.aclose.assert_awaited_once()
        mock_redis_cb_client.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_build_rag_composition_exposes_qdrant_and_cache_redis_clients():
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
        "HttpRerankerAdapter",
        "HydeService",
        "RrfFusionService",
        "QueryDecomposer",
        "HybridSearchUseCase",
        "Redis",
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
        sentinel_qdrant_client = MagicMock(name="rag_qdrant_client")
        mocks["AsyncQdrantClient"].return_value = sentinel_qdrant_client

        sentinel_llm_cache_redis = MagicMock(name="llm_cache_redis")
        sentinel_semantic_cache_redis = MagicMock(name="semantic_cache_redis")
        mocks["Redis"].side_effect = [sentinel_llm_cache_redis, sentinel_semantic_cache_redis]

        mocks["QdrantVectorAdapter"].return_value = AsyncMock()
        mocks["RedisSemanticCacheAdapter"].return_value = AsyncMock()
        mocks["ConversationSessionRepository"].return_value = AsyncMock()
        mocks["BookmarkRepository"].return_value = AsyncMock()

        composition = await build_rag_composition(
            settings, mongo_db_mock, redis_mock, redis_cb_mock
        )

        assert composition.qdrant_client is sentinel_qdrant_client
        assert composition.llm_cache_redis is sentinel_llm_cache_redis
        assert composition.semantic_cache_redis is sentinel_semantic_cache_redis


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failing_client",
    [None, "llm_cache_redis", "rag_qdrant_client", "knowledge_qdrant_client"],
)
async def test_lifespan_closes_all_composition_clients_and_isolates_partial_failures(
    failing_client: str | None,
):
    from fastapi import FastAPI

    from ai_service.main import lifespan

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

    mock_reranker = MagicMock()
    mock_reranker.aclose = AsyncMock()

    mock_llm_cache_redis = MagicMock()
    mock_llm_cache_redis.aclose = AsyncMock(
        side_effect=RuntimeError("llm_cache_redis close failed")
        if failing_client == "llm_cache_redis"
        else None
    )

    mock_semantic_cache_redis = MagicMock()
    mock_semantic_cache_redis.aclose = AsyncMock()

    mock_rag_qdrant = MagicMock()
    mock_rag_qdrant.close = AsyncMock(
        side_effect=RuntimeError("rag qdrant close failed")
        if failing_client == "rag_qdrant_client"
        else None
    )

    mock_knowledge_qdrant = MagicMock()
    mock_knowledge_qdrant.close = AsyncMock(
        side_effect=RuntimeError("knowledge qdrant close failed")
        if failing_client == "knowledge_qdrant_client"
        else None
    )

    mock_rag_composition = MagicMock()
    mock_rag_composition.llm_cache = MagicMock()
    mock_rag_composition.semantic_cache = MagicMock()
    mock_rag_composition.reranker = mock_reranker
    mock_rag_composition.llm_cache_redis = mock_llm_cache_redis
    mock_rag_composition.semantic_cache_redis = mock_semantic_cache_redis
    mock_rag_composition.qdrant_client = mock_rag_qdrant

    mock_knowledge_composition = MagicMock()
    mock_knowledge_composition.qdrant_client = mock_knowledge_qdrant

    mock_ask_consumer = AsyncMock()
    mock_ingest_consumer = AsyncMock()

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
        async with lifespan(test_app):
            pass

    mock_ask_consumer.stop.assert_awaited_once()
    mock_ingest_consumer.stop.assert_awaited_once()
    mock_reranker.aclose.assert_awaited_once()
    mock_llm_cache_redis.aclose.assert_awaited_once()
    mock_semantic_cache_redis.aclose.assert_awaited_once()
    mock_rag_qdrant.close.assert_awaited_once()
    mock_knowledge_qdrant.close.assert_awaited_once()
    mock_mongo_client.close.assert_called_once()
    mock_redis_client.aclose.assert_awaited_once()
    mock_redis_cb_client.aclose.assert_awaited_once()
