import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from ai_service.core.config import Settings
from ai_service.knowledge.schemas import SimilaritySearchResult
from ai_service.rag.application.cancellation import is_cancelled_requested
from ai_service.rag.application.command.hybrid_search_command import HybridSearchCommand
from ai_service.rag.application.hyde_service import HydeService
from ai_service.rag.application.query_decomposer_service import QueryDecomposer
from ai_service.rag.application.rrf_fusion_service import RrfFusionService

logger = logging.getLogger(__name__)

DEFAULT_CANDIDATE_K = 40
DEFAULT_RERANKER_TOP_N = 12
DEFAULT_RRF_K = 60
HYDE_SIMILARITY_THRESHOLD = 0.5


async def _noop_hyde() -> str | None:
    return None


async def _noop_decompose() -> list[str]:
    return []


@dataclass(frozen=True)
class HybridSearchResult:
    query_embedding: list[float]
    chunks: list[SimilaritySearchResult]


class HybridSearchUseCase:
    def __init__(
        self,
        embedding_provider: Any,
        vector_store: Any,
        lexical_search: Any,
        reranker: Any,
        rrf_fusion: RrfFusionService,
        hyde_service: HydeService,
        query_decomposer: QueryDecomposer,
        settings: Settings,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
        self._lexical_search = lexical_search
        self._reranker = reranker
        self._rrf_fusion = rrf_fusion
        self._hyde_service = hyde_service
        self._query_decomposer = query_decomposer
        self._candidate_k = settings.hybrid_candidate_k or DEFAULT_CANDIDATE_K
        self._reranker_top_n = settings.reranker_top_n or DEFAULT_RERANKER_TOP_N
        self._rrf_k = settings.rrf_k or DEFAULT_RRF_K
        self._reranker_enabled = settings.reranker_enabled

    async def execute(self, command: HybridSearchCommand) -> HybridSearchResult:
        if await is_cancelled_requested(command.is_cancelled, context="HybridSearchUseCase"):
            return HybridSearchResult(query_embedding=[], chunks=[])

        # Step 1: 메인 쿼리 임베딩 + (요청 시) HyDE 가설 문서 생성 + (복합 질문일 때만)
        # 쿼리 분해를 동시에 시작한다. HyDE·쿼리 분해는 각각 LLM 호출 1회를 태우므로
        # 불필요할 때 건너뛰는 것만으로 지연시간을 크게 줄일 수 있다 — command.use_hyde가
        # false인데도 매번 HyDE를 태우거나, 복합 질문이 아닌데도 매번 분해를 태우던
        # 버그(리팩터링 중 게이트가 빠짐)를 함께 고친다.
        should_decompose = self._query_decomposer.should_decompose(command.query)

        embedding_task: asyncio.Task[list[list[float]]] = asyncio.ensure_future(
            self._embedding_provider.embed([command.query])
        )
        if command.use_hyde:
            hyde_coro = (
                self._hyde_service.generate_hypothetical_document(
                    command.query, is_cancelled=command.is_cancelled
                )
                if command.is_cancelled is not None
                else self._hyde_service.generate_hypothetical_document(command.query)
            )
        else:
            hyde_coro = _noop_hyde()
        hyde_task: asyncio.Task[str | None] = asyncio.ensure_future(hyde_coro)

        if should_decompose:
            decompose_coro = (
                self._query_decomposer.decompose(
                    command.query, is_cancelled=command.is_cancelled
                )
                if command.is_cancelled is not None
                else self._query_decomposer.decompose(command.query)
            )
        else:
            decompose_coro = _noop_decompose()
        decompose_task: asyncio.Task[list[str]] = asyncio.ensure_future(decompose_coro)

        embedding_result, hyde_result, decompose_result = await asyncio.gather(
            embedding_task,
            hyde_task,
            decompose_task,
            return_exceptions=True,
        )

        if isinstance(embedding_result, BaseException):
            raise embedding_result
        query_embedding: list[float] = embedding_result[0]

        hypothetical_doc: str | None
        if isinstance(hyde_result, BaseException):
            if not isinstance(hyde_result, Exception):
                raise hyde_result
            logger.warning(
                "HyDE 가설 문서 생성 태스크가 실패하여 기본 검색으로 폴백합니다.",
                exc_info=(type(hyde_result), hyde_result, hyde_result.__traceback__),
            )
            hypothetical_doc = None
        else:
            hypothetical_doc = hyde_result

        sub_queries: list[str]
        if isinstance(decompose_result, BaseException):
            if not isinstance(decompose_result, Exception):
                raise decompose_result
            logger.warning(
                "쿼리 분해 태스크가 실패하여 단일 원문 검색으로 폴백합니다.",
                exc_info=(
                    type(decompose_result),
                    decompose_result,
                    decompose_result.__traceback__,
                ),
            )
            sub_queries = []
        else:
            sub_queries = decompose_result

        if await is_cancelled_requested(command.is_cancelled, context="HybridSearchUseCase"):
            return HybridSearchResult(query_embedding=query_embedding, chunks=[])

        hyde_embedding: list[float] | None = None
        trimmed_hypothetical = hypothetical_doc.strip() if hypothetical_doc is not None else ""
        if trimmed_hypothetical:
            try:
                hyde_embeddings = await self._embedding_provider.embed([trimmed_hypothetical])
                hyde_embedding = hyde_embeddings[0]
            except Exception:
                logger.warning(
                    "HyDE 가설 문서 임베딩 생성에 실패하여 HyDE 벡터 검색을 생략합니다.",
                    exc_info=True,
                )
            if await is_cancelled_requested(command.is_cancelled, context="HybridSearchUseCase"):
                return HybridSearchResult(query_embedding=query_embedding, chunks=[])

        # Step 2: 멀티 쿼리 병렬 검색 (Vector + Lexical)
        search_tasks: list[tuple[str, Any]] = [
            ("vector", self._vector_store.find_similar(query_embedding, self._candidate_k)),
            ("lexical", self._lexical_search.search_by_text(command.query, self._candidate_k)),
        ]

        if hyde_embedding is not None:
            search_tasks.append(
                (
                    "hyde_vector",
                    self._vector_store.find_similar(
                        hyde_embedding, self._candidate_k, HYDE_SIMILARITY_THRESHOLD
                    ),
                )
            )

        normalized_query = command.query.strip()
        seen_sub_queries: set[str] = {normalized_query}
        for sub_q in sub_queries:
            cleaned_sub_q = sub_q.strip()
            if not cleaned_sub_q or cleaned_sub_q in seen_sub_queries:
                continue
            seen_sub_queries.add(cleaned_sub_q)
            search_tasks.append(
                (
                    "sub_lexical",
                    self._lexical_search.search_by_text(cleaned_sub_q, self._candidate_k),
                )
            )

        raw_results = await asyncio.gather(
            *(coro for _, coro in search_tasks),
            return_exceptions=True,
        )

        for result in raw_results:
            if isinstance(result, BaseException) and not isinstance(result, Exception):
                raise result

        search_lists: list[list[SimilaritySearchResult]] = []
        succeeded_count = 0
        first_error: Exception | None = None
        for (label, _), result in zip(search_tasks, raw_results, strict=True):
            if isinstance(result, BaseException):
                if not isinstance(result, Exception):
                    raise result
                if first_error is None:
                    first_error = result
                logger.warning(
                    "하이브리드 검색 하위 쿼리 실패 (%s): 나머지 검색 결과로 계속 진행합니다.",
                    label,
                    exc_info=(type(result), result, result.__traceback__),
                )
                continue
            succeeded_count += 1
            if result:
                search_lists.append(result)

        if succeeded_count == 0 and first_error is not None:
            raise first_error

        if await is_cancelled_requested(command.is_cancelled, context="HybridSearchUseCase"):
            return HybridSearchResult(query_embedding=query_embedding, chunks=[])

        # Step 3: RRF(Reciprocal Rank Fusion) 융합
        fused = self._rrf_fusion.fuse(search_lists, self._rrf_k)
        candidates = fused[: self._candidate_k]

        # Step 4: 리랭커 적용 (활성화 시)
        if self._reranker_enabled and candidates:
            try:
                reranked = await self._reranker.rerank(
                    command.query, candidates, self._reranker_top_n
                )
                chunks = (
                    reranked
                    if reranked
                    else self._deduplicate_by_document(candidates[: self._reranker_top_n])
                )
            except Exception:
                logger.warning(
                    "리랭커 호출에 실패하여 RRF 상위 결과로 폴백합니다.",
                    exc_info=True,
                )
                chunks = self._deduplicate_by_document(candidates[: self._reranker_top_n])
        else:
            chunks = self._deduplicate_by_document(candidates[: self._reranker_top_n])

        return HybridSearchResult(query_embedding=query_embedding, chunks=chunks)

    @staticmethod
    def _deduplicate_by_document(
        candidates: list[SimilaritySearchResult],
    ) -> list[SimilaritySearchResult]:
        seen_documents: set[str] = set()
        deduped: list[SimilaritySearchResult] = []
        for c in candidates:
            if c.metadata.document_id not in seen_documents:
                seen_documents.add(c.metadata.document_id)
                deduped.append(c)
        return deduped


__all__ = [
    "DEFAULT_CANDIDATE_K",
    "DEFAULT_RERANKER_TOP_N",
    "DEFAULT_RRF_K",
    "HybridSearchResult",
    "HybridSearchUseCase",
]
