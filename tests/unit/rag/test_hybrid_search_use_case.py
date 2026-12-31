import asyncio
import logging
import warnings
from unittest.mock import AsyncMock

import pytest

from ai_service.core.config import Settings
from ai_service.knowledge.repository import QdrantVectorAdapter
from ai_service.knowledge.schemas import SimilaritySearchResult, VectorDocumentMetadata
from ai_service.rag.application.command.hybrid_search_command import HybridSearchCommand
from ai_service.rag.application.hybrid_search_use_case import HybridSearchUseCase
from ai_service.rag.application.hyde_service import HydeService
from ai_service.rag.application.query_decomposer_service import QueryDecomposer
from ai_service.rag.application.rrf_fusion_service import RrfFusionService
from ai_service.rag.infrastructure.search.qdrant_text_search_adapter import (
    QdrantTextSearchAdapter,
)


def _make_result(document_id: str, chunk_index: int, score: float) -> SimilaritySearchResult:
    return SimilaritySearchResult(
        text=f"chunk-{document_id}-{chunk_index}",
        score=score,
        metadata=VectorDocumentMetadata(
            document_id=document_id, file_name="doc.txt", chunk_index=chunk_index
        ),
    )


@pytest.fixture
def mock_vector_store() -> AsyncMock:
    # spec=QdrantVectorAdapter여야 실제 어댑터에 없는 메서드를 호출하면 AttributeError로 걸러진다.
    mock = AsyncMock(spec=QdrantVectorAdapter)
    mock.find_similar.return_value = [_make_result("doc-1", 0, 0.9)]
    return mock


@pytest.fixture
def mock_lexical_search() -> AsyncMock:
    mock = AsyncMock(spec=QdrantTextSearchAdapter)
    mock.search_by_text.return_value = [_make_result("doc-2", 0, 0.5)]
    return mock


@pytest.fixture
def mock_embedding_provider() -> AsyncMock:
    mock = AsyncMock()
    mock.embed.return_value = [[0.1, 0.2, 0.3]]
    return mock


@pytest.fixture
def mock_reranker() -> AsyncMock:
    return AsyncMock()


@pytest.fixture
def mock_hyde_service() -> AsyncMock:
    mock = AsyncMock(spec=HydeService)
    mock.generate_hypothetical_document.return_value = None
    return mock


@pytest.fixture
def mock_query_decomposer() -> AsyncMock:
    mock = AsyncMock(spec=QueryDecomposer)
    mock.should_decompose.return_value = False
    mock.decompose.return_value = []
    return mock


def _make_use_case(
    mock_vector_store: AsyncMock,
    mock_lexical_search: AsyncMock,
    mock_embedding_provider: AsyncMock,
    mock_reranker: AsyncMock,
    mock_hyde_service: AsyncMock,
    mock_query_decomposer: AsyncMock,
    *,
    reranker_enabled: bool = False,
) -> HybridSearchUseCase:
    settings = Settings(reranker_enabled=reranker_enabled)
    return HybridSearchUseCase(
        embedding_provider=mock_embedding_provider,
        vector_store=mock_vector_store,
        lexical_search=mock_lexical_search,
        reranker=mock_reranker,
        rrf_fusion=RrfFusionService(),
        hyde_service=mock_hyde_service,
        query_decomposer=mock_query_decomposer,
        settings=settings,
    )


class TestHybridSearchUseCase:
    async def test_실제_어댑터_메서드명과_일치하는_이름으로_검색을_호출한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        result = await use_case.execute(HybridSearchCommand(question="질문입니다"))

        mock_vector_store.find_similar.assert_awaited_once()
        mock_lexical_search.search_by_text.assert_awaited_once()
        assert len(result.chunks) > 0

    async def test_use_hyde가_false이면_HyDE_생성과_추가_벡터검색을_건너뛴다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        await use_case.execute(HybridSearchCommand(question="질문입니다", use_hyde=False))

        mock_hyde_service.generate_hypothetical_document.assert_not_called()
        assert mock_vector_store.find_similar.await_count == 1
        assert mock_embedding_provider.embed.await_count == 1

    async def test_복합_질문이_아니면_쿼리_분해를_건너뛴다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        mock_query_decomposer.should_decompose.return_value = False
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        await use_case.execute(HybridSearchCommand(question="단순 질문입니다"))

        mock_query_decomposer.decompose.assert_not_called()
        assert mock_lexical_search.search_by_text.await_count == 1

    async def test_복합_질문이면_분해된_서브쿼리마다_추가_키워드검색을_수행한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        mock_query_decomposer.should_decompose.return_value = True
        mock_query_decomposer.decompose.return_value = ["서브 질문 1", "서브 질문 2"]
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        await use_case.execute(
            HybridSearchCommand(question="이거 그리고 저거는 각각 어떻게 되나요?")
        )

        mock_query_decomposer.decompose.assert_awaited_once()
        # 원 질문 1회 + 서브쿼리 2회 = 총 3회 키워드 검색
        assert mock_lexical_search.search_by_text.await_count == 3

    async def test_HyDE_가설문서가_생성되면_임계값과_함께_추가_벡터검색을_호출한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        mock_hyde_service.generate_hypothetical_document.return_value = "가설 문서"
        mock_embedding_provider.embed.side_effect = [
            [[0.1, 0.2, 0.3]],
            [[0.4, 0.5, 0.6]],
        ]
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        await use_case.execute(HybridSearchCommand(question="질문입니다", use_hyde=True))

        assert mock_vector_store.find_similar.await_count == 2
        hyde_call_args = mock_vector_store.find_similar.await_args_list[1].args
        assert hyde_call_args == ([0.4, 0.5, 0.6], 40, 0.5)

    async def test_HyDE_생성이_예외를_던져도_메인_벡터와_키워드_검색은_정상_완료된다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mock_hyde_service.generate_hypothetical_document.side_effect = RuntimeError("HyDE 실패")
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        with caplog.at_level(logging.WARNING):
            result = await use_case.execute(
                HybridSearchCommand(question="질문입니다", use_hyde=True)
            )

        assert len(result.chunks) > 0
        assert mock_embedding_provider.embed.await_count == 1
        assert mock_vector_store.find_similar.await_count == 1
        assert mock_lexical_search.search_by_text.await_count == 1
        assert any(record.levelno == logging.WARNING for record in caplog.records)

    @pytest.mark.parametrize("blank_doc", ["", "   ", "\n\t"])
    async def test_HyDE가_공백_문자열을_반환하면_추가_임베딩과_HyDE_검색을_건너뛴다(
        self,
        blank_doc: str,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        mock_hyde_service.generate_hypothetical_document.return_value = blank_doc
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        result = await use_case.execute(HybridSearchCommand(question="질문입니다", use_hyde=True))

        assert len(result.chunks) > 0
        assert mock_embedding_provider.embed.await_count == 1
        assert mock_vector_store.find_similar.await_count == 1
        assert mock_lexical_search.search_by_text.await_count == 1

    async def test_HyDE_임베딩_2차_호출이_실패해도_메인_검색_결과를_반환한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mock_hyde_service.generate_hypothetical_document.return_value = "유효한 가설 문서"
        mock_embedding_provider.embed.side_effect = [
            [[0.1, 0.2, 0.3]],
            RuntimeError("임베딩 API 일시 오류"),
        ]
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        with caplog.at_level(logging.WARNING):
            result = await use_case.execute(
                HybridSearchCommand(question="질문입니다", use_hyde=True)
            )

        assert len(result.chunks) > 0
        assert mock_embedding_provider.embed.await_count == 2
        assert mock_vector_store.find_similar.await_count == 1
        assert mock_lexical_search.search_by_text.await_count == 1
        assert any(record.levelno == logging.WARNING for record in caplog.records)

    async def test_쿼리_분해가_예외를_던져도_원문_질문_기반_검색을_정상_완료한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mock_query_decomposer.should_decompose.return_value = True
        mock_query_decomposer.decompose.side_effect = RuntimeError("분해 실패")
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        with caplog.at_level(logging.WARNING):
            result = await use_case.execute(
                HybridSearchCommand(question="A 그리고 B는 어떻게 되나요?")
            )

        assert len(result.chunks) > 0
        assert mock_vector_store.find_similar.await_count == 1
        assert mock_lexical_search.search_by_text.await_count == 1
        assert any(record.levelno == logging.WARNING for record in caplog.records)

    async def test_서브쿼리에서_공백과_원문_동일_및_중복_항목은_추가_검색에서_제외한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        mock_query_decomposer.should_decompose.return_value = True
        mock_query_decomposer.decompose.return_value = [
            "",
            "   ",
            "A 그리고 B",
            "  A 그리고 B  ",
            "서브 질문 1",
            " 서브 질문 1 ",
            "서브 질문 2",
        ]
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        await use_case.execute(HybridSearchCommand(question="A 그리고 B"))

        called_queries = [
            call.args[0] for call in mock_lexical_search.search_by_text.await_args_list
        ]
        assert called_queries == ["A 그리고 B", "서브 질문 1", "서브 질문 2"]

    async def test_메인_임베딩_실패_시_예외를_전파하고_보조_태스크를_누수_없이_정리한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        hyde_finished = False
        decompose_finished = False

        async def slow_hyde(_query: str) -> str | None:
            nonlocal hyde_finished
            await asyncio.sleep(0.01)
            hyde_finished = True
            return "가설 문서"

        async def slow_decompose(_query: str) -> list[str]:
            nonlocal decompose_finished
            await asyncio.sleep(0.01)
            decompose_finished = True
            return ["서브 1"]

        mock_embedding_provider.embed.side_effect = RuntimeError("메인 임베딩 실패")
        mock_hyde_service.generate_hypothetical_document.side_effect = slow_hyde
        mock_query_decomposer.should_decompose.return_value = True
        mock_query_decomposer.decompose.side_effect = slow_decompose

        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            with pytest.raises(RuntimeError, match="메인 임베딩 실패"):
                await use_case.execute(
                    HybridSearchCommand(question="A 그리고 B", use_hyde=True)
                )

        assert hyde_finished is True
        assert decompose_finished is True
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    async def test_보조_태스크의_CancelledError는_삼키지_않고_전파한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        mock_hyde_service.generate_hypothetical_document.side_effect = asyncio.CancelledError()
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        with pytest.raises(asyncio.CancelledError):
            await use_case.execute(HybridSearchCommand(question="질문입니다", use_hyde=True))

    async def test_렉시컬_검색_실패_시_메인_벡터_결과로_완료하고_질문_원문_없이_경고를_기록한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        secret_question = "민감한 사용자 질문 원문 ABC-999"
        mock_vector_store.find_similar.return_value = [_make_result("doc-vec", 0, 0.92)]
        mock_lexical_search.search_by_text.side_effect = TimeoutError("렉시컬 타임아웃")
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        with caplog.at_level(logging.WARNING):
            result = await use_case.execute(HybridSearchCommand(question=secret_question))

        assert [chunk.metadata.document_id for chunk in result.chunks] == ["doc-vec"]
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warning_records) == 1
        assert "lexical" in warning_records[0].getMessage()
        assert secret_question not in warning_records[0].getMessage()
        assert warning_records[0].exc_info is not None

    async def test_HyDE_벡터_검색과_서브쿼리_일부_실패_시_성공_결과로_정상_완료한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mock_hyde_service.generate_hypothetical_document.return_value = "가설 문서"
        mock_embedding_provider.embed.side_effect = [
            [[0.1, 0.2, 0.3]],
            [[0.4, 0.5, 0.6]],
        ]
        mock_query_decomposer.should_decompose.return_value = True
        mock_query_decomposer.decompose.return_value = ["서브 질문 1", "서브 질문 2"]

        mock_vector_store.find_similar.side_effect = [
            [_make_result("doc-main", 0, 0.9)],
            TimeoutError("HyDE 벡터 검색 타임아웃"),
        ]
        mock_lexical_search.search_by_text.side_effect = [
            [_make_result("doc-lex", 0, 0.6)],
            RuntimeError("서브쿼리 1 실패"),
            [_make_result("doc-sub2", 0, 0.7)],
        ]
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        with caplog.at_level(logging.WARNING):
            result = await use_case.execute(
                HybridSearchCommand(question="복합 질문 원문", use_hyde=True)
            )

        doc_ids = {chunk.metadata.document_id for chunk in result.chunks}
        assert doc_ids == {"doc-main", "doc-lex", "doc-sub2"}
        warning_messages = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert any("hyde_vector" in msg for msg in warning_messages)
        assert any("sub_lexical" in msg for msg in warning_messages)
        assert all("복합 질문 원문" not in msg for msg in warning_messages)

    async def test_메인_벡터_검색이_실패해도_렉시컬_검색이_성공하면_정상_완료한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mock_vector_store.find_similar.side_effect = ConnectionError("벡터 일시 오류")
        mock_lexical_search.search_by_text.return_value = [_make_result("doc-lex", 0, 0.8)]
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        with caplog.at_level(logging.WARNING):
            result = await use_case.execute(HybridSearchCommand(question="질문입니다"))

        assert [chunk.metadata.document_id for chunk in result.chunks] == ["doc-lex"]
        assert any(
            r.levelno == logging.WARNING and "vector" in r.getMessage() for r in caplog.records
        )

    async def test_일부_검색이_빈_리스트로_성공하고_나머지가_실패하면_예외_없이_빈_결과를_반환한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        mock_vector_store.find_similar.return_value = []
        mock_lexical_search.search_by_text.side_effect = TimeoutError("렉시컬 타임아웃")
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        result = await use_case.execute(HybridSearchCommand(question="질문입니다"))

        assert result.chunks == []

    async def test_모든_검색이_동시에_실패하면_빈_결과_대신_첫_번째_예외를_재전파한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        mock_hyde_service.generate_hypothetical_document.return_value = "가설 문서"
        mock_embedding_provider.embed.side_effect = [
            [[0.1, 0.2, 0.3]],
            [[0.4, 0.5, 0.6]],
        ]
        mock_query_decomposer.should_decompose.return_value = True
        mock_query_decomposer.decompose.return_value = ["서브 질문 1"]

        mock_vector_store.find_similar.side_effect = [
            ConnectionError("Qdrant 메인 벡터 전면 장애"),
            TimeoutError("HyDE 벡터 장애"),
        ]
        mock_lexical_search.search_by_text.side_effect = [
            RuntimeError("렉시컬 장애"),
            RuntimeError("서브쿼리 장애"),
        ]
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        with pytest.raises(ConnectionError, match="Qdrant 메인 벡터 전면 장애"):
            await use_case.execute(HybridSearchCommand(question="질문입니다", use_hyde=True))

    async def test_Step2_검색_중_CancelledError는_삼키지_않고_전파한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        mock_vector_store.find_similar.return_value = [_make_result("doc-1", 0, 0.9)]
        mock_lexical_search.search_by_text.side_effect = asyncio.CancelledError()
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        with pytest.raises(asyncio.CancelledError):
            await use_case.execute(HybridSearchCommand(question="질문입니다"))

    async def test_reranker_활성화_시_후보가_비어_있으면_리랭커를_호출하지_않는다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        mock_vector_store.find_similar.return_value = []
        mock_lexical_search.search_by_text.return_value = []
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
            reranker_enabled=True,
        )

        result = await use_case.execute(HybridSearchCommand(question="매칭 없는 질문"))

        assert result.chunks == []
        mock_reranker.rerank.assert_not_called()

    async def test_reranker가_예외를_던지면_경고_후_RRF_문서_중복_제거_결과로_폴백한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mock_vector_store.find_similar.return_value = [
            _make_result("doc-1", 0, 0.9),
            _make_result("doc-1", 1, 0.8),
        ]
        mock_lexical_search.search_by_text.return_value = [_make_result("doc-2", 0, 0.7)]
        mock_reranker.rerank.side_effect = RuntimeError("리랭커 내부 오류")
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
            reranker_enabled=True,
        )

        with caplog.at_level(logging.WARNING):
            result = await use_case.execute(HybridSearchCommand(question="질문입니다"))

        doc_ids = [chunk.metadata.document_id for chunk in result.chunks]
        assert len(doc_ids) == 2
        assert set(doc_ids) == {"doc-1", "doc-2"}
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    async def test_Step4_리랭커의_CancelledError는_삼키지_않고_전파한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        mock_reranker.rerank.side_effect = asyncio.CancelledError()
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
            reranker_enabled=True,
        )

        with pytest.raises(asyncio.CancelledError):
            await use_case.execute(HybridSearchCommand(question="질문입니다"))

    async def test_진입_전_취소_시_외부_호출_0회로_빈_결과를_즉시_반환한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        mock_query_decomposer.should_decompose.return_value = True
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
            reranker_enabled=True,
        )

        result = await use_case.execute(
            HybridSearchCommand(
                question="A 그리고 B는 어떻게 되나요?",
                use_hyde=True,
                is_cancelled=lambda: True,
            )
        )

        assert result.query_embedding == []
        assert result.chunks == []
        mock_embedding_provider.embed.assert_not_called()
        mock_hyde_service.generate_hypothetical_document.assert_not_called()
        mock_query_decomposer.decompose.assert_not_called()
        mock_vector_store.find_similar.assert_not_called()
        mock_lexical_search.search_by_text.assert_not_called()
        mock_reranker.rerank.assert_not_called()

    async def test_Step1_호출_시_is_cancelled가_있을_때만_HyDE와_분해기에_전파한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        mock_query_decomposer.should_decompose.return_value = True
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        def check_cb() -> bool:
            return False

        await use_case.execute(
            HybridSearchCommand(question="A 그리고 B", use_hyde=True, is_cancelled=check_cb)
        )
        mock_hyde_service.generate_hypothetical_document.assert_awaited_once_with(
            "A 그리고 B", is_cancelled=check_cb
        )
        mock_query_decomposer.decompose.assert_awaited_once_with(
            "A 그리고 B", is_cancelled=check_cb
        )

        mock_hyde_service.generate_hypothetical_document.reset_mock()
        mock_query_decomposer.decompose.reset_mock()

        await use_case.execute(
            HybridSearchCommand(question="A 그리고 B", use_hyde=True, is_cancelled=None)
        )
        mock_hyde_service.generate_hypothetical_document.assert_awaited_once_with("A 그리고 B")
        mock_query_decomposer.decompose.assert_awaited_once_with("A 그리고 B")

    async def test_Step1_완료_직후_취소_시_HyDE_임베딩_Qdrant_리랭커를_건너뛴다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        cancelled = False

        async def hyde_then_cancel(_query: str, **_kwargs: object) -> str:
            nonlocal cancelled
            cancelled = True
            return "생성된 가설 문서"

        mock_hyde_service.generate_hypothetical_document.side_effect = hyde_then_cancel
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
            reranker_enabled=True,
        )

        result = await use_case.execute(
            HybridSearchCommand(
                question="연차 휴가 사용 규정",
                use_hyde=True,
                is_cancelled=lambda: cancelled,
            )
        )

        assert result.query_embedding == [0.1, 0.2, 0.3]
        assert result.chunks == []
        assert mock_embedding_provider.embed.await_count == 1
        mock_vector_store.find_similar.assert_not_called()
        mock_lexical_search.search_by_text.assert_not_called()
        mock_reranker.rerank.assert_not_called()

    async def test_Step1_5_HyDE_임베딩_완료_직후_취소_시_Qdrant와_리랭커를_건너뛴다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        cancelled = False
        embed_calls = 0

        async def embed_side_effect(_texts: list[str]) -> list[list[float]]:
            nonlocal cancelled, embed_calls
            embed_calls += 1
            if embed_calls == 2:
                cancelled = True
                return [[0.4, 0.5, 0.6]]
            return [[0.1, 0.2, 0.3]]

        mock_embedding_provider.embed.side_effect = embed_side_effect
        mock_hyde_service.generate_hypothetical_document.return_value = "유효한 가설 문서"
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
            reranker_enabled=True,
        )

        result = await use_case.execute(
            HybridSearchCommand(
                question="연차 휴가 사용 규정",
                use_hyde=True,
                is_cancelled=lambda: cancelled,
            )
        )

        assert result.query_embedding == [0.1, 0.2, 0.3]
        assert result.chunks == []
        assert mock_embedding_provider.embed.await_count == 2
        mock_vector_store.find_similar.assert_not_called()
        mock_lexical_search.search_by_text.assert_not_called()
        mock_reranker.rerank.assert_not_called()

    async def test_Step2_Qdrant_완료_직후_취소_시_리랭커를_호출하지_않고_빈_청크를_반환한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        cancelled = False

        async def vector_then_cancel(*_args: object) -> list[SimilaritySearchResult]:
            nonlocal cancelled
            cancelled = True
            return [_make_result("doc-1", 0, 0.9)]

        mock_vector_store.find_similar.side_effect = vector_then_cancel
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
            reranker_enabled=True,
        )

        result = await use_case.execute(
            HybridSearchCommand(
                question="질문입니다",
                use_hyde=False,
                is_cancelled=lambda: cancelled,
            )
        )

        assert result.query_embedding == [0.1, 0.2, 0.3]
        assert result.chunks == []
        mock_vector_store.find_similar.assert_awaited_once()
        mock_lexical_search.search_by_text.assert_awaited_once()
        mock_reranker.rerank.assert_not_called()

    async def test_is_cancelled_콜백_예외는_Fail_Open으로_경고_후_전체_검색을_정상_완료한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        async def broken_cb() -> bool:
            raise RuntimeError("redis timeout")

        mock_reranker.rerank.return_value = [_make_result("doc-1", 0, 0.95)]
        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
            reranker_enabled=True,
        )

        with caplog.at_level(logging.WARNING):
            result = await use_case.execute(
                HybridSearchCommand(
                    question="질문입니다",
                    use_hyde=False,
                    is_cancelled=broken_cb,
                )
            )

        assert [c.metadata.document_id for c in result.chunks] == ["doc-1"]
        mock_reranker.rerank.assert_awaited_once()
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    async def test_is_cancelled_비동기_콜백의_CancelledError는_전파한다(
        self,
        mock_vector_store: AsyncMock,
        mock_lexical_search: AsyncMock,
        mock_embedding_provider: AsyncMock,
        mock_reranker: AsyncMock,
        mock_hyde_service: AsyncMock,
        mock_query_decomposer: AsyncMock,
    ) -> None:
        async def cancelling_cb() -> bool:
            raise asyncio.CancelledError()

        use_case = _make_use_case(
            mock_vector_store,
            mock_lexical_search,
            mock_embedding_provider,
            mock_reranker,
            mock_hyde_service,
            mock_query_decomposer,
        )

        with pytest.raises(asyncio.CancelledError):
            await use_case.execute(
                HybridSearchCommand(question="질문입니다", is_cancelled=cancelling_cb)
            )
