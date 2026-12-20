import logging

from fastapi import APIRouter, Depends, HTTPException, Response

from ai_service.core.security import require_admin_api_key
from ai_service.knowledge.dependencies import (
    DocumentRepositoryDep,
    IngestUseCaseDep,
    LlmCacheDep,
    SemanticCacheDep,
    VectorStoreDep,
)
from ai_service.knowledge.schemas import ChunkOut, DocumentOut, IngestDocumentCommand

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/knowledge/documents", tags=["knowledge"], dependencies=[Depends(require_admin_api_key)]
)


@router.get("", response_model=list[DocumentOut], response_model_by_alias=True)
async def list_documents(repo: DocumentRepositoryDep) -> list[DocumentOut]:
    documents = await repo.find_all()
    return [DocumentOut.from_domain(d) for d in documents]


@router.get("/{document_id}", response_model=DocumentOut, response_model_by_alias=True)
async def get_document(document_id: str, repo: DocumentRepositoryDep) -> DocumentOut:
    document = await repo.find_by_id(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail=f"문서를 찾을 수 없습니다: {document_id}")
    return DocumentOut.from_domain(document)


@router.get("/{document_id}/chunks", response_model=list[ChunkOut], response_model_by_alias=True)
async def list_chunks(document_id: str, vector_store: VectorStoreDep) -> list[ChunkOut]:
    chunks = await vector_store.find_chunks_by_document_id(document_id)
    return [ChunkOut(chunkIndex=c.metadata.chunk_index, text=c.text) for c in chunks]


@router.get("/{document_id}/file")
async def get_document_file(document_id: str, repo: DocumentRepositoryDep) -> Response:
    result = await repo.get_original_file(document_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"원본 파일을 찾을 수 없습니다: {document_id}")
    content, file_name, mime_type = result
    return Response(
        content=content,
        media_type=mime_type,
        headers={"Content-Disposition": f'inline; filename="{file_name}"'},
    )


@router.post("/{document_id}/retry", response_model=DocumentOut, response_model_by_alias=True)
async def retry_document_ingest(
    document_id: str,
    repo: DocumentRepositoryDep,
    ingest_use_case: IngestUseCaseDep,
) -> DocumentOut:
    document = await repo.find_by_id(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail=f"문서를 찾을 수 없습니다: {document_id}")

    original_file = await repo.get_original_file(document_id)
    if original_file is None:
        raise HTTPException(status_code=404, detail=f"원본 파일을 찾을 수 없습니다: {document_id}")

    content, file_name, mime_type = original_file
    command = IngestDocumentCommand(
        document_id=document.id,
        file_name=file_name,
        mime_type=mime_type,
        content=content,
    )
    processed = await ingest_use_case.execute(command)
    return DocumentOut.from_domain(processed)


@router.delete("/{document_id}", status_code=204)
async def delete_document(
    document_id: str,
    repo: DocumentRepositoryDep,
    vector_store: VectorStoreDep,
    llm_cache: LlmCacheDep,
    semantic_cache: SemanticCacheDep,
) -> None:
    await vector_store.delete_by_document_id(document_id)
    await repo.remove(document_id)
    if llm_cache is not None:
        try:
            await llm_cache.invalidate_all()
        except Exception:
            logger.warning(
                "문서 삭제 후 LLM 캐시 무효화 실패 (무시하고 계속 진행): document_id=%s",
                document_id,
                exc_info=True,
            )
    if semantic_cache is not None:
        try:
            await semantic_cache.invalidate_all()
        except Exception:
            logger.warning(
                "문서 삭제 후 시맨틱 캐시 무효화 실패 (무시하고 계속 진행): document_id=%s",
                document_id,
                exc_info=True,
            )


__all__ = ["router"]
