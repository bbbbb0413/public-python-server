from typing import Annotated, Any

from fastapi import Depends, Request

from ai_service.core.database import MongoDbDep
from ai_service.knowledge.application.ingest_document_use_case import IngestDocumentUseCase
from ai_service.knowledge.repository import DocumentRepository, QdrantVectorAdapter


def get_document_repository(db: MongoDbDep) -> DocumentRepository:
    return DocumentRepository(db)


def get_vector_store(request: Request) -> QdrantVectorAdapter:
    return request.app.state.vector_store  # type: ignore[no-any-return]


def get_ingest_use_case(request: Request) -> IngestDocumentUseCase:
    return request.app.state.ingest_use_case  # type: ignore[no-any-return]


def get_llm_cache(request: Request) -> Any | None:
    return getattr(request.app.state, "llm_cache", None)


def get_semantic_cache(request: Request) -> Any | None:
    return getattr(request.app.state, "semantic_cache", None)


DocumentRepositoryDep = Annotated[Any, Depends(get_document_repository)]
VectorStoreDep = Annotated[Any, Depends(get_vector_store)]
IngestUseCaseDep = Annotated[Any, Depends(get_ingest_use_case)]
LlmCacheDep = Annotated[Any | None, Depends(get_llm_cache)]
SemanticCacheDep = Annotated[Any | None, Depends(get_semantic_cache)]

__all__ = [
    "DocumentRepositoryDep",
    "IngestUseCaseDep",
    "LlmCacheDep",
    "SemanticCacheDep",
    "VectorStoreDep",
    "get_document_repository",
    "get_ingest_use_case",
    "get_llm_cache",
    "get_semantic_cache",
    "get_vector_store",
]
