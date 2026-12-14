import asyncio
import logging
from collections.abc import AsyncIterator
from unittest.mock import MagicMock

import pytest

from ai_service.llm_gateway.application.fallback_service import AllFallbacksFailedError
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.schemas import GatewayCallCommand
from ai_service.rag.application.conversational_query_rewriter_service import (
    DEFAULT_TENANT as REWRITER_DEFAULT_TENANT,
)
from ai_service.rag.application.conversational_query_rewriter_service import (
    QUERY_REWRITE_FEATURE,
    ConversationalQueryRewriter,
)
from ai_service.rag.application.hyde_service import (
    DEFAULT_TENANT as HYDE_DEFAULT_TENANT,
)
from ai_service.rag.application.hyde_service import (
    HYDE_FEATURE,
    HydeService,
)
from ai_service.rag.application.query_decomposer_service import (
    DEFAULT_TENANT as DECOMPOSER_DEFAULT_TENANT,
)
from ai_service.rag.application.query_decomposer_service import (
    MAX_SUB_QUERIES,
    QUERY_DECOMPOSE_FEATURE,
    QueryDecomposer,
)


def _make_gateway(
    tokens: list[str] | None = None,
    *,
    error: BaseException | None = None,
    captured_commands: list[GatewayCallCommand] | None = None,
) -> MagicMock:
    mock_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(command: GatewayCallCommand) -> AsyncIterator[str]:
        if captured_commands is not None:
            captured_commands.append(command)
        if error is not None:
            raise error
        for token in tokens or []:
            yield token

    mock_gateway.stream.side_effect = fake_stream
    return mock_gateway


class TestConversationalQueryRewriter:
    async def test_정상_재작성_시_게이트웨이_feature와_기본_tenant를_전달한다(self) -> None:
        captured: list[GatewayCallCommand] = []
        gateway = _make_gateway(["산업안전보건법 ", "적용 대상"], captured_commands=captured)
        rewriter = ConversationalQueryRewriter(gateway)
        history = [
            {"role": "user", "content": "산업안전보건법이 뭐야?"},
            {"role": "assistant", "content": "근로자 안전과 보건을 위한 법률입니다."},
        ]

        result = await rewriter.rewrite("그것 적용 대상 알려줘", history)

        assert result == "산업안전보건법 적용 대상"
        assert len(captured) == 1
        assert captured[0].feature == QUERY_REWRITE_FEATURE == "rag-query-rewrite"
        assert captured[0].tenant == REWRITER_DEFAULT_TENANT == "default"
        assert len(captured[0].messages) == 1

    async def test_지정된_tenant를_GatewayCallCommand에_전달한다(self) -> None:
        captured: list[GatewayCallCommand] = []
        gateway = _make_gateway(["재작성된 질문"], captured_commands=captured)
        rewriter = ConversationalQueryRewriter(gateway)
        history = [{"role": "user", "content": "이전 질문"}]

        result = await rewriter.rewrite("그것 자세히", history, tenant="tenant-alpha")

        assert result == "재작성된 질문"
        assert captured[0].tenant == "tenant-alpha"

    async def test_게이트웨이_예외_발생_시_경고_로그를_남기고_원문_질문을_반환한다(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        gateway = _make_gateway(error=AllFallbacksFailedError(["gpt-4o", "gpt-4o-mini"]))
        rewriter = ConversationalQueryRewriter(gateway)
        history = [{"role": "user", "content": "이전 질문"}]

        with caplog.at_level(logging.WARNING):
            result = await rewriter.rewrite("그것 자세히 알려줘", history)

        assert result == "그것 자세히 알려줘"
        assert any(record.levelno == logging.WARNING for record in caplog.records)

    async def test_공백_응답_시_경고_로그를_남기고_원문_질문을_반환한다(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        gateway = _make_gateway(["   ", "\n\t"])
        rewriter = ConversationalQueryRewriter(gateway)
        history = [{"role": "user", "content": "이전 질문"}]

        with caplog.at_level(logging.WARNING):
            result = await rewriter.rewrite("그것 자세히 알려줘", history)

        assert result == "그것 자세히 알려줘"
        assert any(record.levelno == logging.WARNING for record in caplog.records)

    @pytest.mark.parametrize(
        ("question", "history"),
        [
            ("", [{"role": "user", "content": "이전 질문"}]),
            ("   ", [{"role": "user", "content": "이전 질문"}]),
            ("그것?", []),
        ],
    )
    async def test_빈_질문이나_빈_이력이면_LLM을_호출하지_않고_원문을_반환한다(
        self, question: str, history: list[dict[str, str]]
    ) -> None:
        gateway = _make_gateway(["호출되면 안 됨"])
        rewriter = ConversationalQueryRewriter(gateway)

        result = await rewriter.rewrite(question, history)

        assert result == question
        gateway.stream.assert_not_called()

    async def test_CancelledError는_삼키지_않고_전파한다(self) -> None:
        gateway = _make_gateway(error=asyncio.CancelledError())
        rewriter = ConversationalQueryRewriter(gateway)
        history = [{"role": "user", "content": "이전 질문"}]

        with pytest.raises(asyncio.CancelledError):
            await rewriter.rewrite("그것 자세히 알려줘", history)


class TestHydeService:
    async def test_정상_호출_시_게이트웨이_feature와_기본_tenant를_전달하고_공백을_정리한다(
        self,
    ) -> None:
        captured: list[GatewayCallCommand] = []
        gateway = _make_gateway(["  가설 문서 ", "본문입니다.  \n"], captured_commands=captured)
        service = HydeService(gateway)

        result = await service.generate_hypothetical_document("연차 휴가 사용 규정")

        assert result == "가설 문서 본문입니다."
        assert len(captured) == 1
        assert captured[0].feature == HYDE_FEATURE == "rag-hyde"
        assert captured[0].tenant == HYDE_DEFAULT_TENANT == "default"

    async def test_지정된_tenant를_GatewayCallCommand에_전달한다(self) -> None:
        captured: list[GatewayCallCommand] = []
        gateway = _make_gateway(["가설 답변"], captured_commands=captured)
        service = HydeService(gateway)

        result = await service.generate_hypothetical_document(
            "연차 휴가 사용 규정", tenant="tenant-beta"
        )

        assert result == "가설 답변"
        assert captured[0].tenant == "tenant-beta"

    async def test_generate_hypothetical은_공백을_제거한_문자열을_반환한다(self) -> None:
        captured: list[GatewayCallCommand] = []
        gateway = _make_gateway(["  가설 ", "문서  "], captured_commands=captured)
        service = HydeService(gateway)

        result = await service.generate_hypothetical("연차 규정", tenant="tenant-gamma")

        assert result == "가설 문서"
        assert captured[0].feature == "rag-hyde"
        assert captured[0].tenant == "tenant-gamma"

    async def test_should_apply가_False이면_LLM을_호출하지_않고_None을_반환한다(self) -> None:
        gateway = _make_gateway(["호출되면 안 됨"])
        service = HydeService(gateway)

        # 단어 수 2개(< MIN_QUERY_WORDS=3)
        result = await service.generate_hypothetical_document("짧은 질문")

        assert result is None
        gateway.stream.assert_not_called()

    async def test_게이트웨이_예외_발생_시_경고_로그를_남기고_None을_반환한다(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        gateway = _make_gateway(error=AllFallbacksFailedError(["gpt-4o"]))
        service = HydeService(gateway)

        with caplog.at_level(logging.WARNING):
            result = await service.generate_hypothetical_document("연차 휴가 사용 규정")

        assert result is None
        assert any(record.levelno == logging.WARNING for record in caplog.records)

    async def test_공백만_반환하면_None을_반환한다(self) -> None:
        gateway = _make_gateway(["   ", "\n"])
        service = HydeService(gateway)

        result = await service.generate_hypothetical_document("연차 휴가 사용 규정")

        assert result is None

    async def test_CancelledError는_삼키지_않고_전파한다(self) -> None:
        gateway = _make_gateway(error=asyncio.CancelledError())
        service = HydeService(gateway)

        with pytest.raises(asyncio.CancelledError):
            await service.generate_hypothetical_document("연차 휴가 사용 규정")


class TestQueryDecomposer:
    async def test_정상_분해_시_게이트웨이_feature와_기본_tenant를_전달하고_최대_개수로_절단한다(
        self,
    ) -> None:
        captured: list[GatewayCallCommand] = []
        gateway = _make_gateway(
            ["- 질문 1\n- 질문 2\n", "- 질문 3\n- 질문 4"],
            captured_commands=captured,
        )
        decomposer = QueryDecomposer(gateway)

        result = await decomposer.decompose("질문 1 그리고 질문 2 또한 질문 3 더불어 질문 4")

        assert result == ["질문 1", "질문 2", "질문 3"]
        assert len(result) == MAX_SUB_QUERIES
        assert len(captured) == 1
        assert captured[0].feature == QUERY_DECOMPOSE_FEATURE == "rag-query-decompose"
        assert captured[0].tenant == DECOMPOSER_DEFAULT_TENANT == "default"

    async def test_지정된_tenant를_GatewayCallCommand에_전달한다(self) -> None:
        captured: list[GatewayCallCommand] = []
        gateway = _make_gateway(["- 서브 질문 A\n- 서브 질문 B"], captured_commands=captured)
        decomposer = QueryDecomposer(gateway)

        result = await decomposer.decompose("A 그리고 B", tenant="tenant-delta")

        assert result == ["서브 질문 A", "서브 질문 B"]
        assert captured[0].tenant == "tenant-delta"

    @pytest.mark.parametrize("question", ["", "   ", "\t\n"])
    async def test_빈_질문이면_LLM을_호출하지_않고_빈_리스트를_반환한다(
        self, question: str
    ) -> None:
        gateway = _make_gateway(["- 호출되면 안 됨"])
        decomposer = QueryDecomposer(gateway)

        result = await decomposer.decompose(question)

        assert result == []
        gateway.stream.assert_not_called()

    async def test_게이트웨이_예외_발생_시_경고_로그를_남기고_빈_리스트를_반환한다(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        gateway = _make_gateway(error=AllFallbacksFailedError(["gpt-4o"]))
        decomposer = QueryDecomposer(gateway)

        with caplog.at_level(logging.WARNING):
            result = await decomposer.decompose("A 그리고 B는 어떻게 되나요?")

        assert result == []
        assert any(record.levelno == logging.WARNING for record in caplog.records)

    async def test_유효한_서브쿼리가_없으면_경고_로그를_남기고_빈_리스트를_반환한다(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        gateway = _make_gateway(["   \n-\n-   "])
        decomposer = QueryDecomposer(gateway)

        with caplog.at_level(logging.WARNING):
            result = await decomposer.decompose("A 그리고 B는 어떻게 되나요?")

        assert result == []
        assert any(record.levelno == logging.WARNING for record in caplog.records)

    async def test_CancelledError는_삼키지_않고_전파한다(self) -> None:
        gateway = _make_gateway(error=asyncio.CancelledError())
        decomposer = QueryDecomposer(gateway)

        with pytest.raises(asyncio.CancelledError):
            await decomposer.decompose("A 그리고 B는 어떻게 되나요?")
