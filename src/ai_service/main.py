import inspect
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from motor.motor_asyncio import AsyncIOMotorClient
from redis.asyncio import Redis

from ai_service.core.config import get_settings
from ai_service.feedback.router import router as feedback_router
from ai_service.knowledge.infrastructure.messaging.ingest_requested_consumer import (
    IngestRequestedConsumer,
)
from ai_service.knowledge.knowledge_composition import build_knowledge_composition
from ai_service.knowledge.router import router as knowledge_router
from ai_service.llm_gateway.circuit_breaker import CIRCUIT_BREAKER_DB
from ai_service.llm_gateway.router import router as llm_gateway_router
from ai_service.observability.router import router as observability_router
from ai_service.prompt.router import router as prompt_router
from ai_service.rag.infrastructure.messaging.ask_requested_consumer import (
    AskRequestedConsumer,
)
from ai_service.rag.rag_composition import build_rag_composition
from ai_service.rag.router import router as rag_router

logger = logging.getLogger(__name__)


async def _safe_close_resource(resource: Any, method_name: str, label: str) -> None:
    if resource is None:
        return
    close_fn = getattr(resource, method_name, None)
    if not callable(close_fn):
        return
    try:
        result = close_fn()
        if inspect.isawaitable(result):
            await result
    except Exception:
        logger.warning(
            "%s 정리 중 오류가 발생했습니다.",
            label,
            exc_info=True,
        )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()

    mongo_client: AsyncIOMotorClient[dict[str, Any]] = AsyncIOMotorClient(
        settings.mongodb_vector_uri
    )
    redis_client: Redis = Redis(
        host=settings.redis_db_host, port=settings.redis_db_port, decode_responses=True
    )
    redis_cb_client: Redis = Redis(
        host=settings.redis_db_host,
        port=settings.redis_db_port,
        db=CIRCUIT_BREAKER_DB,
        decode_responses=True,
    )

    app.state.mongo_client = mongo_client
    app.state.mongo_db = mongo_client[settings.mongodb_db_name]
    app.state.redis_client = redis_client
    app.state.redis_cb_client = redis_cb_client

    rag_composition = await build_rag_composition(
        settings, app.state.mongo_db, redis_client, redis_cb_client
    )
    app.state.llm_cache = rag_composition.llm_cache
    app.state.semantic_cache = rag_composition.semantic_cache
    ask_requested_consumer = AskRequestedConsumer(
        settings.kafka_brokers, redis_client, rag_composition
    )
    await ask_requested_consumer.start()
    app.state.ask_requested_consumer = ask_requested_consumer

    knowledge_composition = await build_knowledge_composition(
        settings,
        app.state.mongo_db,
        llm_cache=rag_composition.llm_cache,
        semantic_cache=rag_composition.semantic_cache,
        llm_gateway=rag_composition.llm_gateway_service,
    )
    app.state.vector_store = knowledge_composition.vector_store
    app.state.ingest_use_case = knowledge_composition.ingest_use_case
    ingest_requested_consumer = IngestRequestedConsumer(
        settings.kafka_brokers, redis_client, knowledge_composition
    )
    await ingest_requested_consumer.start()
    app.state.ingest_requested_consumer = ingest_requested_consumer

    try:
        yield
    finally:
        await ask_requested_consumer.stop()
        await ingest_requested_consumer.stop()
        await _safe_close_resource(
            getattr(rag_composition, "reranker", None),
            "aclose",
            "리랭커 HTTP 클라이언트",
        )
        await _safe_close_resource(
            getattr(rag_composition, "llm_cache_redis", None),
            "aclose",
            "LLM 캐시 Redis 클라이언트",
        )
        await _safe_close_resource(
            getattr(rag_composition, "semantic_cache_redis", None),
            "aclose",
            "시맨틱 캐시 Redis 클라이언트",
        )
        await _safe_close_resource(
            getattr(rag_composition, "qdrant_client", None),
            "close",
            "RAG Qdrant 클라이언트",
        )
        await _safe_close_resource(
            getattr(knowledge_composition, "qdrant_client", None),
            "close",
            "지식베이스 Qdrant 클라이언트",
        )
        await _safe_close_resource(mongo_client, "close", "MongoDB 클라이언트")
        await _safe_close_resource(redis_client, "aclose", "Redis 클라이언트")
        await _safe_close_resource(redis_cb_client, "aclose", "서킷 브레이커 Redis 클라이언트")


app = FastAPI(title="AI Service", version="0.1.0", lifespan=lifespan)

app.include_router(llm_gateway_router)
app.include_router(prompt_router)
app.include_router(observability_router)
app.include_router(rag_router)
app.include_router(knowledge_router)
app.include_router(feedback_router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


__all__ = ["app"]
