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
