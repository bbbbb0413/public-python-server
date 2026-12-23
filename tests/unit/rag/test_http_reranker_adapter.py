import asyncio
import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from ai_service.knowledge.schemas import SimilaritySearchResult, VectorDocumentMetadata
from ai_service.rag.infrastructure.search.http_reranker_adapter import (
    DEFAULT_RERANKER_TIMEOUT_SECONDS,
    HttpRerankerAdapter,
)


def _make_chunk(
    idx: int,
    *,
    score: float = 0.5,
    parent_text: str | None = None,
) -> SimilaritySearchResult:
    return SimilaritySearchResult(
        text=f"chunk-text-{idx}",
        score=score,
        metadata=VectorDocumentMetadata(
            document_id=f"doc-{idx}",
            file_name=f"file-{idx}.txt",
            chunk_index=idx,
            parent_text=parent_text,
        ),
    )


def _make_response(status_code: int, json_body: Any = None) -> httpx.Response:
    request = httpx.Request("POST", "https://reranker.example.com/rerank")
    if json_body is not None:
        return httpx.Response(status_code, json=json_body, request=request)
    return httpx.Response(status_code, content=b"not-json", request=request)


class TestHttpRerankerAdapter:
    async def test_빈_chunks_입력_시_HTTP_호출이나_경고_없이_빈_리스트를_반환한다(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        adapter = HttpRerankerAdapter(
            "https://reranker.example.com/rerank",
            "secret-key",
            http_client=mock_client,
        )

        with caplog.at_level(logging.WARNING):
            result = await adapter.rerank("질문", [], top_n=5)

        assert result == []
        mock_client.post.assert_not_called()
        assert not caplog.records

    @pytest.mark.parametrize("top_n", [0, -1, -3])
    async def test_top_n이_0_이하이면_HTTP_호출이나_경고_없이_빈_리스트를_반환한다(
        self, top_n: int, caplog: pytest.LogCaptureFixture
    ) -> None:
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        adapter = HttpRerankerAdapter(
            "https://reranker.example.com/rerank",
            "secret-key",
            http_client=mock_client,
        )
        chunks = [_make_chunk(0), _make_chunk(1)]

        with caplog.at_level(logging.WARNING):
            result = await adapter.rerank("질문", chunks, top_n=top_n)

        assert result == []
        mock_client.post.assert_not_called()
        assert not caplog.records

    async def test_api_url이_미설정이면_경고_후_원본_상위_top_n을_반환한다(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        adapter = HttpRerankerAdapter(None, None)
        chunks = [_make_chunk(0), _make_chunk(1), _make_chunk(2)]

        with caplog.at_level(logging.WARNING):
            result = await adapter.rerank("질문", chunks, top_n=2)

        assert result == chunks[:2]
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    async def test_정상_응답을_relevance_score_내림차순으로_정렬하고_top_n만_반환한다(
        self,
    ) -> None:
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = _make_response(
            200,
            {
                "results": [
                    {"index": 0, "relevance_score": 0.4},
                    {"index": 2, "relevance_score": 0.95},
                    {"index": 1, "relevance_score": 0.75},
                ]
            },
        )
        adapter = HttpRerankerAdapter(
            "https://reranker.example.com/rerank",
            "test-api-key",
            timeout=3.5,
            http_client=mock_client,
        )
        chunks = [
            _make_chunk(0, parent_text="parent-0"),
            _make_chunk(1),
            _make_chunk(2, parent_text="parent-2"),
        ]

        result = await adapter.rerank("테스트 질문", chunks, top_n=2)

        assert len(result) == 2
        assert result[0].text == "chunk-text-2"
        assert result[0].score == 0.95
        assert result[0].metadata == chunks[2].metadata
        assert result[1].text == "chunk-text-1"
        assert result[1].score == 0.75
        assert result[1].metadata == chunks[1].metadata

        mock_client.post.assert_awaited_once()
        _, kwargs = mock_client.post.call_args
        assert kwargs["headers"] == {
            "Content-Type": "application/json",
            "Authorization": "Bearer test-api-key",
        }
        assert kwargs["json"] == {
            "query": "테스트 질문",
            "documents": ["parent-0", "chunk-text-1", "parent-2"],
            "top_n": 2,
        }
        assert kwargs["timeout"] == httpx.Timeout(3.5)

    async def test_내부_클라이언트를_재사용하고_명시적_타임아웃을_적용하며_aclose로_정리한다(
        self,
    ) -> None:
        real_async_client_cls = httpx.AsyncClient
        created_clients: list[MagicMock] = []

        def fake_async_client(*, timeout: httpx.Timeout) -> MagicMock:
            client = MagicMock(spec=real_async_client_cls)
            client.is_closed = False
            client.timeout = timeout
            client.post = AsyncMock(
                return_value=_make_response(
                    200,
                    {"results": [{"index": 0, "relevance_score": 0.8}]},
                )
            )

            async def _aclose() -> None:
                client.is_closed = True

            client.aclose = AsyncMock(side_effect=_aclose)
            created_clients.append(client)
            return client

        with patch(
            "ai_service.rag.infrastructure.search.http_reranker_adapter.httpx.AsyncClient",
            side_effect=fake_async_client,
        ):
            adapter = HttpRerankerAdapter("https://reranker.example.com/rerank", None)
            chunks = [_make_chunk(0)]

            res1 = await adapter.rerank("질문 1", chunks, top_n=1)
            res2 = await adapter.rerank("질문 2", chunks, top_n=1)

            assert res1[0].score == 0.8
            assert res2[0].score == 0.8
            assert len(created_clients) == 1
            owned = created_clients[0]
            assert owned.timeout == httpx.Timeout(DEFAULT_RERANKER_TIMEOUT_SECONDS)
            assert owned.post.await_count == 2
            assert owned.post.await_args_list[0].kwargs["timeout"] == httpx.Timeout(
                DEFAULT_RERANKER_TIMEOUT_SECONDS
            )

            await adapter.aclose()
            owned.aclose.assert_awaited_once()
            assert owned.is_closed is True

            # 두 번째 aclose 호출은 안전하게 no-op
            await adapter.aclose()
            owned.aclose.assert_awaited_once()

    async def test_외부_주입_클라이언트는_aclose_호출_시_닫지_않는다(self) -> None:
        external_client = AsyncMock(spec=httpx.AsyncClient)
        external_client.is_closed = False
        external_client.post.return_value = _make_response(
            200, {"results": [{"index": 0, "relevance_score": 0.7}]}
        )
        adapter = HttpRerankerAdapter(
            "https://reranker.example.com/rerank",
            None,
            http_client=external_client,
        )

        await adapter.rerank("질문", [_make_chunk(0)], top_n=1)
        await adapter.aclose()

        external_client.aclose.assert_not_called()

    async def test_비정상_항목과_중복_인덱스를_필터링하고_유효_항목만_정렬해_반환한다(
        self,
    ) -> None:
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "results": [
                "not-a-dict",
                {"index": -1, "relevance_score": 0.99},
                {"index": 99, "relevance_score": 0.99},
                {"index": 3, "relevance_score": 0.99},
                {"index": True, "relevance_score": 0.99},
                {"index": False, "relevance_score": 0.99},
                {"index": "0", "relevance_score": 0.99},
                {"index": 0, "relevance_score": float("nan")},
                {"index": 0, "relevance_score": float("inf")},
                {"index": 0, "relevance_score": float("-inf")},
                {"index": 0, "relevance_score": None},
                {"index": 0, "relevance_score": True},
                {"index": 0, "relevance_score": 0.4},
                {"index": 0, "relevance_score": 0.9},
                {"index": 0, "relevance_score": 0.6},
                {"index": 2, "relevance_score": 0.8},
                {"index": 1, "relevance_score": 0.5},
            ]
        }
        mock_client.post.return_value = mock_response
        adapter = HttpRerankerAdapter(
            "https://reranker.example.com/rerank",
            None,
            http_client=mock_client,
        )
        chunks = [_make_chunk(0), _make_chunk(1), _make_chunk(2)]

        result = await adapter.rerank("질문", chunks, top_n=2)

        assert len(result) == 2
        assert result[0].text == "chunk-text-0"
        assert result[0].score == 0.9
        assert result[1].text == "chunk-text-2"
        assert result[1].score == 0.8

    @pytest.mark.parametrize(
        "invalid_body",
        [
            {"results": []},
            {"results": [{"index": -1, "relevance_score": 0.8}]},
            {"results": [{"index": 0, "relevance_score": float("nan")}]},
            {"results": "not-a-list"},
            {"items": [{"index": 0, "relevance_score": 0.8}]},
            [{"index": 0, "relevance_score": 0.8}],
            None,
        ],
    )
    async def test_응답_구조_오류_또는_유효_항목_0건이면_경고_후_원본_순서로_폴백한다(
        self, invalid_body: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = invalid_body
        mock_client.post.return_value = mock_response
        adapter = HttpRerankerAdapter(
            "https://reranker.example.com/rerank",
            None,
            http_client=mock_client,
        )
        chunks = [_make_chunk(0), _make_chunk(1), _make_chunk(2)]

        with caplog.at_level(logging.WARNING):
            result = await adapter.rerank("질문", chunks, top_n=2)

        assert result == chunks[:2]
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    @pytest.mark.parametrize(
        "failure",
        [
            _make_response(500, {"error": "internal"}),
            _make_response(503, {"error": "unavailable"}),
            _make_response(200, None),  # invalid JSON
            httpx.ReadTimeout("timeout"),
            httpx.ConnectError("connection refused"),
        ],
    )
    async def test_HTTP_오류_타임아웃_네트워크_JSON_실패_시_경고_후_원본_순서로_폴백한다(
        self, failure: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        if isinstance(failure, Exception):
            mock_client.post.side_effect = failure
        else:
            mock_client.post.return_value = failure
        adapter = HttpRerankerAdapter(
            "https://reranker.example.com/rerank",
            None,
            http_client=mock_client,
        )
        chunks = [_make_chunk(0), _make_chunk(1), _make_chunk(2)]

        with caplog.at_level(logging.WARNING):
            result = await adapter.rerank("질문", chunks, top_n=2)

        assert result == chunks[:2]
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    async def test_CancelledError는_삼키지_않고_전파한다(self) -> None:
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.side_effect = asyncio.CancelledError()
        adapter = HttpRerankerAdapter(
            "https://reranker.example.com/rerank",
            None,
            http_client=mock_client,
        )

        with pytest.raises(asyncio.CancelledError):
            await adapter.rerank("질문", [_make_chunk(0)], top_n=1)
