import logging
import re
from typing import cast
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from ai_service.core.security import require_admin_api_key
from ai_service.knowledge.application.ingest_document_use_case import (
    CancelCheckCallback,
    IngestCancelledError,
)
from ai_service.knowledge.dependencies import (
    DocumentRepositoryDep,
    IngestUseCaseDep,
    LlmCacheDep,
    SemanticCacheDep,
    VectorStoreDep,
)
from ai_service.knowledge.schemas import ChunkOut, DocumentOut, IngestDocumentCommand

logger = logging.getLogger(__name__)

_CONTROL_AND_QUOTE_RE = re.compile(r'[\x00-\x1f\x7f"]')
_PATH_SPLIT_RE = re.compile(r"[/\\]+")
_MULTI_DOT_RE = re.compile(r"\.{2,}")
_SAFE_ASCII_EXT_RE = re.compile(r"^[A-Za-z0-9]{1,10}$")
_UNSAFE_ASCII_STEM_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_MULTI_SPACE_RE = re.compile(r" +")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_NO_REQUEST: Request = cast(Request, None)


def _sanitize_file_name(raw: str) -> str:
    segments = [seg for seg in _PATH_SPLIT_RE.split(raw) if seg]
    base = segments[-1] if segments else ""
    cleaned = _CONTROL_AND_QUOTE_RE.sub("", base)
    cleaned = _MULTI_DOT_RE.sub(".", cleaned)
    return cleaned.strip(" .")


def _build_ascii_fallback(sanitized: str) -> str:
    raw_stem = sanitized
    safe_ext = ""
    if "." in sanitized:
        candidate_stem, candidate_ext = sanitized.rsplit(".", 1)
        if _SAFE_ASCII_EXT_RE.fullmatch(candidate_ext):
            raw_stem = candidate_stem
            safe_ext = f".{candidate_ext}"

    ascii_stem = _UNSAFE_ASCII_STEM_RE.sub("", raw_stem)
    ascii_stem = _MULTI_SPACE_RE.sub(" ", ascii_stem)
    ascii_stem = _MULTI_UNDERSCORE_RE.sub("_", ascii_stem)
    ascii_stem = _MULTI_DOT_RE.sub(".", ascii_stem)
    ascii_stem = ascii_stem.strip(" ._-")

    if not ascii_stem:
        ascii_stem = "document"

    return f"{ascii_stem}{safe_ext}"


def build_content_disposition(file_name: str, fallback_name: str = "document") -> str:
    """RFC 5987 형식의 안전한 latin-1 호환 Content-Disposition 헤더 문자열을 생성한다."""
    safe_fallback = _sanitize_file_name(fallback_name) or "document"
    sanitized = _sanitize_file_name(file_name) or safe_fallback
    ascii_fallback = _build_ascii_fallback(sanitized)
    encoded = quote(sanitized, safe="-._~")
    return f'inline; filename="{ascii_fallback}"; filename*=UTF-8\'\'{encoded}'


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
        headers={"Content-Disposition": build_content_disposition(file_name)},
    )


@router.post("/{document_id}/retry", response_model=DocumentOut, response_model_by_alias=True)
async def retry_document_ingest(
    document_id: str,
    repo: DocumentRepositoryDep,
    ingest_use_case: IngestUseCaseDep,
    request: Request = _NO_REQUEST,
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

    is_cancelled: CancelCheckCallback | None = None
    if request is not None:
        disconnected = False

        async def _is_disconnected() -> bool:
            nonlocal disconnected
            if disconnected:
                return True
            if await request.is_disconnected():
                disconnected = True
                return True
            return False

        is_cancelled = _is_disconnected

    try:
        processed = await ingest_use_case.execute(command, is_cancelled=is_cancelled)
    except IngestCancelledError as exc:
        raise HTTPException(
            status_code=499,
            detail=str(exc) or "문서 인제스트가 취소되었습니다.",
        ) from exc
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
    deleted = await repo.remove(document_id)
    if deleted is False:
        return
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


__all__ = ["build_content_disposition", "router"]
