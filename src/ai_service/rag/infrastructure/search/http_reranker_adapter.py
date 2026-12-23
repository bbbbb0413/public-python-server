import logging
import math
from typing import Any

import httpx

from ai_service.knowledge.schemas import SimilaritySearchResult

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_TIMEOUT_SECONDS = 5.0


class HttpRerankerAdapter:
    def __init__(
        self,
        api_url: str | None,
        api_key: str | None,
        timeout: float = DEFAULT_RERANKER_TIMEOUT_SECONDS,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_url = api_url
        self._api_key = api_key
        self._timeout = httpx.Timeout(timeout)
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None or self._owned_client.is_closed:
            self._owned_client = httpx.AsyncClient(timeout=self._timeout)
        return self._owned_client

    async def aclose(self) -> None:
        if self._owned_client is not None:
            client = self._owned_client
            self._owned_client = None
            if not client.is_closed:
                await client.aclose()

    async def rerank(
        self, query: str, chunks: list[SimilaritySearchResult], top_n: int
    ) -> list[SimilaritySearchResult]:
        if not chunks or top_n <= 0:
            return []

        if not self._api_url:
            logger.warning("RERANKER_API_URL이 설정되지 않아 리랭킹을 건너뜁니다.")
            return chunks[:top_n]

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        try:
            client = self._get_client()
            response = await client.post(
                self._api_url,
                headers=headers,
                json={
                    "query": query,
                    "documents": [c.metadata.parent_text or c.text for c in chunks],
                    "top_n": top_n,
                },
                timeout=self._timeout,
            )

            if response.status_code >= 400:
                logger.warning(
                    "Reranker API 오류 (%d), 원본 순서로 반환합니다.", response.status_code
                )
                return chunks[:top_n]

            data = response.json()
            parsed = self._parse_rerank_results(data, chunks, top_n)
            if parsed is None:
                logger.warning(
                    "Reranker API 응답 형식이 올바르지 않거나 유효 결과가 없어 "
                    "원본 순서로 반환합니다."
                )
                return chunks[:top_n]
            return parsed
        except Exception as e:
            logger.warning("Reranker API 호출 실패: %s, 원본 순서로 반환합니다.", e)
            return chunks[:top_n]

    @staticmethod
    def _parse_rerank_results(
        data: Any,
        chunks: list[SimilaritySearchResult],
        top_n: int,
    ) -> list[SimilaritySearchResult] | None:
        if not isinstance(data, dict):
            return None

        raw_results = data.get("results")
        if not isinstance(raw_results, list):
            return None

        best_scores_by_index: dict[int, float] = {}
        chunk_count = len(chunks)
        for item in raw_results:
            if not isinstance(item, dict):
                continue

            index = item.get("index")
            if isinstance(index, bool) or not isinstance(index, int):
                continue
            if index < 0 or index >= chunk_count:
                continue

            score = item.get("relevance_score")
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                continue
            score_float = float(score)
            if not math.isfinite(score_float):
                continue

            existing = best_scores_by_index.get(index)
            if existing is None or score_float > existing:
                best_scores_by_index[index] = score_float

        if not best_scores_by_index:
            return None

        ranked = sorted(
            best_scores_by_index.items(),
            key=lambda pair: pair[1],
            reverse=True,
        )[:top_n]
        return [
            SimilaritySearchResult(
                text=chunks[index].text,
                score=score,
                metadata=chunks[index].metadata,
            )
            for index, score in ranked
        ]


__all__ = [
    "DEFAULT_RERANKER_TIMEOUT_SECONDS",
    "HttpRerankerAdapter",
]
