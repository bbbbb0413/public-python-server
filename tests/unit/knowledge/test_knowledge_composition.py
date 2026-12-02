from contextlib import ExitStack
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from motor.motor_asyncio import AsyncIOMotorDatabase

from ai_service.core.config import Settings
from ai_service.knowledge.knowledge_composition import build_knowledge_composition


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
