from contextlib import ExitStack
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from motor.motor_asyncio import AsyncIOMotorDatabase

from ai_service.core.config import Settings
from ai_service.knowledge.knowledge_composition import build_knowledge_composition
from ai_service.main import lifespan


@pytest.mark.asyncio
async def test_build_knowledge_composition_forwards_llm_cache_to_ingest_use_case() -> None:
    settings = Settings(
        node_env="test",
        qdrant_url="http://localhost:6333",
        qdrant_api_key="key",
        embedding_dimension=1536,
    )
    mongo_db_mock = MagicMock(spec=AsyncIOMotorDatabase)
    sentinel_llm_cache = MagicMock()

    patches = [
        "build_llm_provider",
        "build_embedding_provider",
        "AsyncQdrantClient",
        "QdrantVectorAdapter",
        "DocumentRepository",
        "RagContentValidator",
        "IngestDocumentUseCase",
    ]

    with ExitStack() as stack:
        mocks = {
            name: stack.enter_context(
                patch(f"ai_service.knowledge.knowledge_composition.{name}")
            )
            for name in patches
        }
        mocks["QdrantVectorAdapter"].return_value = AsyncMock()

        await build_knowledge_composition(settings, mongo_db_mock, llm_cache=sentinel_llm_cache)

        mocks["IngestDocumentUseCase"].assert_called_once()
        _, kwargs = mocks["IngestDocumentUseCase"].call_args
        assert kwargs.get("llm_cache") is sentinel_llm_cache
        assert kwargs.get("semantic_cache") is None


@pytest.mark.asyncio
async def test_build_knowledge_composition_forwards_semantic_cache_to_ingest_use_case() -> None:
    settings = Settings(
        node_env="test",
        qdrant_url="http://localhost:6333",
        qdrant_api_key="key",
        embedding_dimension=1536,
    )
    mongo_db_mock = MagicMock(spec=AsyncIOMotorDatabase)
    sentinel_llm_cache = MagicMock()
    sentinel_semantic_cache = MagicMock()

    patches = [
        "build_llm_provider",
        "build_embedding_provider",
        "AsyncQdrantClient",
        "QdrantVectorAdapter",
        "DocumentRepository",
        "RagContentValidator",
        "IngestDocumentUseCase",
    ]

    with ExitStack() as stack:
        mocks = {
            name: stack.enter_context(
                patch(f"ai_service.knowledge.knowledge_composition.{name}")
            )
            for name in patches
        }
        mocks["QdrantVectorAdapter"].return_value = AsyncMock()

        await build_knowledge_composition(
            settings,
            mongo_db_mock,
            llm_cache=sentinel_llm_cache,
            semantic_cache=sentinel_semantic_cache,
        )

        mocks["IngestDocumentUseCase"].assert_called_once()
        _, kwargs = mocks["IngestDocumentUseCase"].call_args
        assert kwargs.get("llm_cache") is sentinel_llm_cache
        assert kwargs.get("semantic_cache") is sentinel_semantic_cache


@pytest.mark.asyncio
async def test_main_lifespan_wires_semantic_cache_to_app_state_and_knowledge_composition() -> None:
    test_app = FastAPI()
    sentinel_llm_cache = MagicMock()
    sentinel_semantic_cache = MagicMock()
    rag_comp = MagicMock(llm_cache=sentinel_llm_cache, semantic_cache=sentinel_semantic_cache)
    knowledge_comp = MagicMock(vector_store=MagicMock(), ingest_use_case=MagicMock())

    mock_mongo_client = MagicMock()
    mock_mongo_client.__getitem__.return_value = MagicMock()
    mock_redis = AsyncMock()
    mock_redis_cb = AsyncMock()

    with ExitStack() as stack:
        stack.enter_context(
            patch("ai_service.main.get_settings", return_value=Settings(node_env="test"))
        )
        stack.enter_context(
            patch("ai_service.main.AsyncIOMotorClient", return_value=mock_mongo_client)
        )
        stack.enter_context(
            patch("ai_service.main.Redis", side_effect=[mock_redis, mock_redis_cb])
        )
        stack.enter_context(
            patch("ai_service.main.build_rag_composition", new=AsyncMock(return_value=rag_comp))
        )
        mock_build_knowledge = stack.enter_context(
            patch(
                "ai_service.main.build_knowledge_composition",
                new=AsyncMock(return_value=knowledge_comp),
            )
        )
        stack.enter_context(
            patch("ai_service.main.AskRequestedConsumer", return_value=AsyncMock())
        )
        stack.enter_context(
            patch("ai_service.main.IngestRequestedConsumer", return_value=AsyncMock())
        )

        async with lifespan(test_app):
            assert test_app.state.llm_cache is sentinel_llm_cache
            assert test_app.state.semantic_cache is sentinel_semantic_cache
            mock_build_knowledge.assert_awaited_once()
            _, kwargs = mock_build_knowledge.await_args
            assert kwargs.get("llm_cache") is sentinel_llm_cache
            assert kwargs.get("semantic_cache") is sentinel_semantic_cache
