import asyncio
import hashlib
import inspect
import io
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from ai_service.knowledge.repository import (
    DocumentRepository,
    QdrantVectorAdapter,
    _to_point_id,
)
from ai_service.knowledge.schemas import (
    Chunk,
    Document,
    IngestDocumentCommand,
    VectorDocument,
    VectorDocumentMetadata,
)
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.schemas import GatewayCallCommand, LlmMessage
from ai_service.rag.application.cancellation import collect_stream_with_cancel
from ai_service.rag.application.filter.rag_content_validator import RagContentValidator

logger = logging.getLogger(__name__)

KOREAN_SENTENCE_ENDINGS = [
    "다. ",
    "요. ",
    "까. ",
    "죠. ",
    "나. ",
    "데. ",
    "네. ",
    "군. ",
    "음. ",
    "지. ",
    "야. ",
    "아. ",
    "어. ",
    "고. ",
    "며. ",
    "고요. ",
    "네요. ",
    "데요. ",
]

# Parent chunks(1536자) — LLM 컨텍스트 전달용
PARENT_CHUNK_SIZE = 1536
PARENT_CHUNK_OVERLAP = 300
# Child chunks(512자) — 벡터 검색용(정밀 매칭)
CHILD_CHUNK_SIZE = 512
CHILD_CHUNK_OVERLAP = 100

CONTEXT_PREFIX_LOOKBACK = 300
CONTEXT_PREFIX_LOOKAHEAD = 100
PARENT_ANCHOR_LENGTH = 100
DOC_SAMPLE_LENGTH = 200
OFFSET_PROBE_LENGTH = 50
CONTEXTUAL_PREFIX_FEATURE = "knowledge-contextual-prefix"
DEFAULT_TENANT = "default"
CHUNK_PROGRESS_START = 45
CHUNK_PROGRESS_END = 65
EMBED_PROGRESS_START = 70
EMBED_PROGRESS_END = 85
_CANCELLED_MESSAGE = "문서 인제스트가 취소되었습니다."

CancelCheckCallback = Callable[[], bool | Awaitable[bool]]


class IngestCancelledError(Exception):
    """문서 인제스트가 취소되었음을 나타내는 예외."""


class IngestDocumentUseCase:
    def __init__(
        self,
        document_repo: DocumentRepository | Any,
        vector_store: QdrantVectorAdapter | Any,
        embedding_provider: Any,
        llm_provider: Any,
        rag_validator: RagContentValidator,
        contextual_embeddings_enabled: bool = False,
        llm_cache: Any | None = None,
        semantic_cache: Any | None = None,
        llm_gateway: LlmGatewayService | Any | None = None,
    ) -> None:
        self._document_repo = document_repo
        self._vector_store = vector_store
        self._embedding_provider = embedding_provider
        self._llm_provider = llm_provider
        self._llm_gateway = llm_gateway
        self._rag_validator = rag_validator
        self._contextual_embeddings_enabled = contextual_embeddings_enabled
        self._llm_cache = llm_cache
        self._semantic_cache = semantic_cache

        self._parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=PARENT_CHUNK_SIZE,
            chunk_overlap=PARENT_CHUNK_OVERLAP,
            separators=["\f", "\n\n", "\n", *KOREAN_SENTENCE_ENDINGS, " ", ""],
        )
        self._child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHILD_CHUNK_SIZE,
            chunk_overlap=CHILD_CHUNK_OVERLAP,
            separators=["\n\n", "\n", *KOREAN_SENTENCE_ENDINGS, " ", ""],
        )

    async def execute(
        self,
        command: IngestDocumentCommand,
        on_progress: Callable[[str, int], Awaitable[None]] | None = None,
        is_cancelled: CancelCheckCallback | None = None,
    ) -> Document:
        if await self._check_cancelled(is_cancelled):
            raise IngestCancelledError(_CANCELLED_MESSAGE)

        existing: Document | None = None
        if command.document_id:
            existing = await self._document_repo.find_by_id(command.document_id)

        if existing is not None:
            document = existing
        else:
            document = Document.create(command.file_name, command.mime_type)
            document = await self._document_repo.persist(document)

        document_id = document.id
        assert document_id is not None
        was_processed = document.status == "processed"

        added_point_ids: list[str] = []

        try:
            # 처리 성공/실패와 무관하게 사용자가 올린 원본은 그대로 보존한다
            # (근거 확인 화면에서 "원문 보기"로 열람하거나, 나중에 재시도할 때 쓴다).
            await self._document_repo.save_original_file(
                document_id, command.content, command.file_name, command.mime_type
            )

            if await self._check_cancelled(is_cancelled):
                raise IngestCancelledError(_CANCELLED_MESSAGE)

            if on_progress:
                await on_progress("extract", 20)
            raw_text = await asyncio.to_thread(
                self._extract_text, command.content, command.mime_type
            )

            if await self._check_cancelled(is_cancelled):
                raise IngestCancelledError(_CANCELLED_MESSAGE)

            verdict = self._rag_validator.inspect_input(raw_text)
            if not verdict.is_allowed():
                raise ValueError(f"인제스트 차단: {verdict.get_reason()}")

            vector_docs = await self._build_vector_docs(
                raw_text,
                document_id,
                command.file_name,
                on_progress=on_progress,
                is_cancelled=is_cancelled,
            )

            if await self._check_cancelled(is_cancelled):
                raise IngestCancelledError(_CANCELLED_MESSAGE)

            existing_point_ids = await self._vector_store.find_point_ids_by_document_id(document_id)
            existing_point_id_set = set(existing_point_ids)

            if await self._check_cancelled(is_cancelled):
                raise IngestCancelledError(_CANCELLED_MESSAGE)

            if on_progress:
                await on_progress("index", 90)
                if await self._check_cancelled(is_cancelled):
                    raise IngestCancelledError(_CANCELLED_MESSAGE)
            await self._vector_store.upsert(vector_docs)

            ordered_new_point_ids = list(dict.fromkeys(_to_point_id(d.id) for d in vector_docs))
            new_point_ids = set(ordered_new_point_ids)
            added_point_ids = [
                pid for pid in ordered_new_point_ids if pid not in existing_point_id_set
            ]
            stale_ids = [pid for pid in existing_point_ids if pid not in new_point_ids]
            if stale_ids:
                await self._vector_store.delete_points_by_ids(stale_ids)

            processed = document.mark_processed(len(vector_docs))
            updated = await self._document_repo.update(processed)
        except IngestCancelledError:
            logger.info(
                "문서 수집 취소: document_id=%s, file_name=%s",
                document_id,
                command.file_name,
            )
            if not was_processed:
                cancelled_doc = document.mark_failed(_CANCELLED_MESSAGE)
                try:
                    await self._document_repo.update(cancelled_doc)
                except Exception:
                    logger.warning(
                        "문서 수집 취소 상태 갱신 실패: document_id=%s",
                        document_id,
                        exc_info=True,
                    )
            raise
        except Exception as exc:
            logger.exception("문서 수집 실패: %s", command.file_name)
            if added_point_ids:
                try:
                    await self._vector_store.delete_points_by_ids(added_point_ids)
                except Exception:
                    logger.warning(
                        "문서 수집 실패 후 신규 벡터 포인트 롤백 실패: document_id=%s, count=%d",
                        document_id,
                        len(added_point_ids),
                        exc_info=True,
                    )
            error_message = str(exc).strip() or "문서 인제스트 처리 중 오류가 발생했습니다."
            if was_processed:
                failed = document.mark_reindex_failed(error_message)
            else:
                failed = document.mark_failed(error_message)
            try:
                await self._document_repo.update(failed)
            except Exception:
                logger.warning(
                    "문서 수집 실패 상태 갱신 실패: document_id=%s",
                    document_id,
                    exc_info=True,
                )
            raise

        await self._invalidate_llm_cache(document_id)
        await self._invalidate_semantic_cache(document_id)
        return updated

    async def _invalidate_llm_cache(self, document_id: str) -> None:
        if self._llm_cache is None:
            return
        try:
            await self._llm_cache.invalidate_all()
        except Exception:
            logger.warning(
                "문서 인제스트 후 LLM 캐시 무효화 실패 (무시하고 계속 진행): document_id=%s",
                document_id,
                exc_info=True,
            )

    async def _invalidate_semantic_cache(self, document_id: str) -> None:
        if self._semantic_cache is None:
            return
        try:
            await self._semantic_cache.invalidate_all()
        except Exception:
            logger.warning(
                "문서 인제스트 후 시맨틱 캐시 무효화 실패 (무시하고 계속 진행): document_id=%s",
                document_id,
                exc_info=True,
            )

    @staticmethod
    async def _check_cancelled(callback: CancelCheckCallback | None) -> bool:
        if callback is None:
            return False
        try:
            result = callback()
            if inspect.isawaitable(result):
                return bool(await result)
            return bool(result)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "IngestDocumentUseCase 취소 여부 확인 실패 (정상 진행)", exc_info=True
            )
            return False

    @staticmethod
    def _compute_loop_progress(completed: int, total: int, start: int, end: int) -> int:
        return start + (completed * (end - start)) // total

    async def _build_vector_docs(
        self,
        raw_text: str,
        document_id: str,
        file_name: str,
        on_progress: Callable[[str, int], Awaitable[None]] | None = None,
        is_cancelled: CancelCheckCallback | None = None,
    ) -> list[VectorDocument]:
        if on_progress:
            await on_progress("chunk", CHUNK_PROGRESS_START)
        parent_texts = self._split_by_paragraph_first(raw_text)
        parent_offsets = self._compute_chunk_offsets(raw_text, parent_texts)
        total_parents = len(parent_texts)

        if self._contextual_embeddings_enabled:
            context_prefixes: list[str] = []
            last_chunk_progress = CHUNK_PROGRESS_START
            for i, parent_text in enumerate(parent_texts):
                if await self._check_cancelled(is_cancelled):
                    raise IngestCancelledError(_CANCELLED_MESSAGE)
                if is_cancelled is not None:
                    prefix = await self._generate_contextual_prefix(
                        file_name,
                        raw_text,
                        parent_text,
                        parent_offsets[i],
                        is_cancelled=is_cancelled,
                    )
                else:
                    prefix = await self._generate_contextual_prefix(
                        file_name, raw_text, parent_text, parent_offsets[i]
                    )
                context_prefixes.append(prefix)
                if on_progress and total_parents > 1:
                    next_progress = self._compute_loop_progress(
                        i + 1, total_parents, CHUNK_PROGRESS_START, CHUNK_PROGRESS_END
                    )
                    if next_progress > last_chunk_progress:
                        if await self._check_cancelled(is_cancelled):
                            raise IngestCancelledError(_CANCELLED_MESSAGE)
                        await on_progress("chunk", next_progress)
                        last_chunk_progress = next_progress
        else:
            context_prefixes = ["" for _ in parent_texts]

        if await self._check_cancelled(is_cancelled):
            raise IngestCancelledError(_CANCELLED_MESSAGE)

        if on_progress:
            await on_progress("embed", EMBED_PROGRESS_START)

        vector_docs: list[VectorDocument] = []
        global_child_index = 0
        last_embed_progress = EMBED_PROGRESS_START

        for pi, parent_text in enumerate(parent_texts):
            if await self._check_cancelled(is_cancelled):
                raise IngestCancelledError(_CANCELLED_MESSAGE)

            parent_id = hashlib.sha256(f"{document_id}:parent:{pi}".encode()).hexdigest()
            context_prefix = context_prefixes[pi]

            child_texts = self._child_splitter.split_text(parent_text)

            # contextual prefix가 없을 때도 parent 앞 100자를 붙여 회사명/섹션 헤더가
            # 모든 child 벡터에 포함되도록 함
            parent_anchor = parent_text[:PARENT_ANCHOR_LENGTH].strip()
            embedding_inputs = [
                (
                    f"{context_prefix or parent_anchor}\n\n{ct}"
                    if (context_prefix or parent_anchor)
                    else ct
                )
                for ct in child_texts
            ]
            embeddings = await self._embedding_provider.embed(embedding_inputs)
            if await self._check_cancelled(is_cancelled):
                raise IngestCancelledError(_CANCELLED_MESSAGE)

            for ci, child_text in enumerate(child_texts):
                chunk = Chunk.of(
                    child_text,
                    global_child_index,
                    document_id,
                    char_count=len(child_text),
                    parent_chunk_id=parent_id,
                )

                vector_docs.append(
                    VectorDocument(
                        id=hashlib.sha256(
                            f"{document_id}:child:{global_child_index}".encode()
                        ).hexdigest(),
                        text=chunk.get_text(),
                        embedding=embeddings[ci],
                        metadata=VectorDocumentMetadata(
                            document_id=document_id,
                            file_name=file_name,
                            chunk_index=chunk.get_index(),
                            char_count=chunk.get_char_count(),
                            parent_text=parent_text,
                            parent_chunk_id=parent_id,
                        ),
                    )
                )
                global_child_index += 1

            if on_progress and total_parents > 1:
                next_progress = self._compute_loop_progress(
                    pi + 1, total_parents, EMBED_PROGRESS_START, EMBED_PROGRESS_END
                )
                if next_progress > last_embed_progress:
                    if await self._check_cancelled(is_cancelled):
                        raise IngestCancelledError(_CANCELLED_MESSAGE)
                    await on_progress("embed", next_progress)
                    last_embed_progress = next_progress

        return vector_docs

    async def _generate_contextual_prefix(
        self,
        doc_title: str,
        full_text: str,
        chunk_text: str,
        chunk_offset: int,
        is_cancelled: CancelCheckCallback | None = None,
    ) -> str:
        if await self._check_cancelled(is_cancelled):
            raise IngestCancelledError(_CANCELLED_MESSAGE)

        if self._llm_gateway is None and self._llm_provider is None:
            logger.warning(
                "Contextual Prefix 생성용 LLM 게이트웨이/프로바이더가 없어 "
                "parent_anchor로 폴백합니다: doc_title=%s",
                doc_title,
            )
            return ""

        context_start = max(0, chunk_offset - CONTEXT_PREFIX_LOOKBACK)
        context_end = min(len(full_text), chunk_offset + len(chunk_text) + CONTEXT_PREFIX_LOOKAHEAD)
        local_context = full_text[context_start:context_end]

        mid = len(full_text) // 2
        doc_sample = (
            f"{full_text[:DOC_SAMPLE_LENGTH]}\n...\n" f"{full_text[mid : mid + DOC_SAMPLE_LENGTH]}"
        )

        messages = [
            LlmMessage(
                role="user",
                content=f"""<document>
제목: {doc_title}
대표 내용: {doc_sample}
</document>

위 문서에서 아래 청크의 핵심 내용을 1문장으로 설명하세요. 설명 문장만 출력하세요.

<chunk>{local_context}</chunk>""",
            )
        ]

        try:
            if self._llm_gateway is not None:
                command = GatewayCallCommand(
                    messages=messages,
                    feature=CONTEXTUAL_PREFIX_FEATURE,
                    tenant=DEFAULT_TENANT,
                )
                stream = self._llm_gateway.stream(command)
            else:
                stream = self._llm_provider.stream(messages)

            raw_prefix, cancelled = await collect_stream_with_cancel(
                stream,
                is_cancelled=is_cancelled,
                context="IngestDocumentUseCase",
            )
            if cancelled:
                raise IngestCancelledError(_CANCELLED_MESSAGE)
        except (asyncio.CancelledError, IngestCancelledError):
            raise
        except Exception:
            logger.warning(
                "Contextual Prefix 생성 실패로 parent_anchor로 폴백합니다: "
                "doc_title=%s, offset=%d",
                doc_title,
                chunk_offset,
                exc_info=True,
            )
            return ""

        prefix = raw_prefix.strip()
        if not prefix:
            logger.warning(
                "Contextual Prefix 응답이 비어 있어 parent_anchor로 폴백합니다: "
                "doc_title=%s, offset=%d",
                doc_title,
                chunk_offset,
            )
            return ""

        return prefix

    def _split_by_paragraph_first(self, text: str) -> list[str]:
        segments = [s for s in re.split(r"\f|\n\n", text) if s.strip()]
        coarse_chunks: list[str] = []
        current = ""

        for seg in segments:
            joined = f"{current}\n\n{seg}" if current else seg
            if len(joined) > PARENT_CHUNK_SIZE and current:
                coarse_chunks.append(current.strip())
                current = seg
            else:
                current = joined
        if current:
            coarse_chunks.append(current.strip())

        result: list[str] = []
        for chunk in coarse_chunks:
            if len(chunk) > PARENT_CHUNK_SIZE:
                result.extend(self._parent_splitter.split_text(chunk))
            else:
                result.append(chunk)

        return result if result else self._parent_splitter.split_text(text)

    @staticmethod
    def _compute_chunk_offsets(full_text: str, chunks: list[str]) -> list[int]:
        offsets: list[int] = []
        search_start = 0
        for chunk in chunks:
            probe = chunk[:OFFSET_PROBE_LENGTH]
            idx = full_text.find(probe, search_start)
            offset = search_start if idx == -1 else idx
            offsets.append(offset)
            if idx != -1:
                search_start = idx + len(chunk)
        return offsets

    def _extract_text(self, content: bytes, mime_type: str) -> str:
        if mime_type == "application/pdf":
            reader = PdfReader(io.BytesIO(content))
            pages_text = [page.extract_text() or "" for page in reader.pages]
            return self._clean_pdf_text("\f".join(pages_text))
        return content.decode("utf-8")

    @staticmethod
    def _clean_pdf_text(text: str) -> str:
        # \f(form feed)는 PDF 페이지 경계 구분자로 보존한다.
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
        text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)
        text = re.sub(r"([가-힣A-Za-z0-9,\.。\)\]'\"])\n([가-힣A-Za-z0-9\(\['\"])", r"\1 \2", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


__all__ = [
    "CHUNK_PROGRESS_END",
    "CHUNK_PROGRESS_START",
    "CONTEXTUAL_PREFIX_FEATURE",
    "CancelCheckCallback",
    "DEFAULT_TENANT",
    "EMBED_PROGRESS_END",
    "EMBED_PROGRESS_START",
    "IngestCancelledError",
    "IngestDocumentUseCase",
]
