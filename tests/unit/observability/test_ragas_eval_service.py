import asyncio
import logging
from collections.abc import AsyncIterator
from unittest.mock import MagicMock

import pytest

from ai_service.core.config import Settings
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.schemas import GatewayCallCommand
from ai_service.observability.schemas import (
    EVAL_MODE_HEURISTIC,
    EVAL_MODE_LLM,
    RagasEvalPayload,
    RagasScores,
)
from ai_service.observability.service import RAGAS_EVAL_FEATURE, RagasEvalService
from tests.unit.observability.fakes import FakeRagasEvaluationRepository


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "llm_provider": "ollama",
        "openai_api_key": None,
        "ragas_llm_eval_enabled": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def _make_gateway_mock(
    tokens: list[str] | None = None,
    exc: BaseException | None = None,
) -> MagicMock:
    gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_cmd: GatewayCallCommand) -> AsyncIterator[str]:
        if exc is not None:
            raise exc
        for token in tokens or []:
            yield token

    gateway.stream.side_effect = fake_stream
    return gateway


async def test_heuristic_scores_persisted_when_no_llm_eval() -> None:
    repo = FakeRagasEvaluationRepository()
    service = RagasEvalService(repo, _settings())

    await service.evaluate(
        RagasEvalPayload(
            trace_id="trace-1",
            question="what is the capital of korea",
            answer="the capital of korea is seoul",
            contexts=["korea capital seoul information"],
        )
    )

    assert len(repo.saved) == 1
    saved = repo.saved[0]
    assert saved.trace_id == "trace-1"
    assert 0.0 <= saved.faithfulness <= 1.0
    assert 0.0 <= saved.answer_relevancy <= 1.0
    assert saved.context_precision == 0.5
    assert saved.eval_mode == EVAL_MODE_HEURISTIC


async def test_empty_answer_or_contexts_scores_zero_faithfulness() -> None:
    repo = FakeRagasEvaluationRepository()
    service = RagasEvalService(repo, _settings())

    await service.evaluate(RagasEvalPayload(trace_id="t", question="q", answer="", contexts=[]))

    assert repo.saved[0].faithfulness == 0.0
    assert repo.saved[0].context_precision == 0.0
    assert repo.saved[0].eval_mode == EVAL_MODE_HEURISTIC


async def test_llm_eval_used_when_injected() -> None:
    repo = FakeRagasEvaluationRepository()

    async def fake_llm_eval(prompt: str) -> RagasScores:
        return RagasScores(faithfulness=0.9, answer_relevancy=0.8, context_precision=0.7)

    service = RagasEvalService(repo, _settings(), llm_eval=fake_llm_eval)

    await service.evaluate(RagasEvalPayload(trace_id="t", question="q", answer="a", contexts=["c"]))

    saved = repo.saved[0]
    assert saved.faithfulness == 0.9
    assert saved.answer_relevancy == 0.8
    assert saved.context_precision == 0.7
    assert saved.eval_mode == EVAL_MODE_LLM


async def test_llm_eval_failure_falls_back_to_heuristic() -> None:
    repo = FakeRagasEvaluationRepository()

    async def failing_llm_eval(prompt: str) -> RagasScores:
        raise ConnectionError("api down")

    service = RagasEvalService(repo, _settings(), llm_eval=failing_llm_eval)

    await service.evaluate(
        RagasEvalPayload(trace_id="t", question="q", answer="a b", contexts=["a b c"])
    )

    assert len(repo.saved) == 1
    assert repo.saved[0].eval_mode == EVAL_MODE_HEURISTIC


async def test_evaluate_preserves_answer_and_contexts() -> None:
    repo = FakeRagasEvaluationRepository()
    service = RagasEvalService(repo, _settings())

    await service.evaluate(
        RagasEvalPayload(
            trace_id="trace-preserved",
            question="지식베이스 질문",
            answer="생성된 답변 본문",
            contexts=["컨텍스트 1", "컨텍스트 2"],
        )
    )

    assert len(repo.saved) == 1
    saved = repo.saved[0]
    assert saved.trace_id == "trace-preserved"
    assert saved.question == "지식베이스 질문"
    assert saved.answer == "생성된 답변 본문"
    assert saved.contexts == ["컨텍스트 1", "컨텍스트 2"]


async def test_gateway_llm_eval_runs_on_ollama_without_openai_key() -> None:
    repo = FakeRagasEvaluationRepository()
    gateway = _make_gateway_mock(
        tokens=['{"faithfulness": 0.92, ', '"answerRelevancy": 0.88, "contextPrecision": 0.81}']
    )
    settings = _settings(llm_provider="ollama", openai_api_key=None, ragas_llm_eval_enabled=True)
    service = RagasEvalService(repo, settings, llm_gateway=gateway)

    await service.evaluate(
        RagasEvalPayload(
            trace_id="trace-gw-1",
            question="환불 기간은?",
            answer="구매 후 7일 이내 환불 가능합니다.",
            contexts=["구매 후 7일 이내에 미개봉 상품은 환불 가능합니다."],
        )
    )

    gateway.stream.assert_called_once()
    cmd: GatewayCallCommand = gateway.stream.call_args.args[0]
    assert cmd.feature == RAGAS_EVAL_FEATURE == "ragas-eval"
    assert cmd.tenant == "default"
    assert len(cmd.messages) == 2
    assert cmd.messages[0].role == "system"
    assert cmd.messages[1].role == "user"

    assert len(repo.saved) == 1
    saved = repo.saved[0]
    assert saved.faithfulness == 0.92
    assert saved.answer_relevancy == 0.88
    assert saved.context_precision == 0.81
    assert saved.eval_mode == EVAL_MODE_LLM


async def test_gateway_llm_eval_parses_code_fence_and_snake_case() -> None:
    repo = FakeRagasEvaluationRepository()
    gateway = _make_gateway_mock(
        tokens=[
            '```json\n{"faithfulness": 0.8, "answer_relevancy": 0.7, "context_precision": 0.6}\n```'
        ]
    )
    settings = _settings(ragas_llm_eval_enabled=True)
    service = RagasEvalService(repo, settings, llm_gateway=gateway)

    await service.evaluate(
        RagasEvalPayload(trace_id="trace-fence", question="q", answer="a", contexts=["c"])
    )

    saved = repo.saved[0]
    assert saved.faithfulness == 0.8
    assert saved.answer_relevancy == 0.7
    assert saved.context_precision == 0.6
    assert saved.eval_mode == EVAL_MODE_LLM


async def test_gateway_llm_eval_parses_surrounding_text_and_zero_boundary() -> None:
    repo = FakeRagasEvaluationRepository()
    gateway = _make_gateway_mock(
        tokens=[
            '평가 결과입니다: '
            '{"faithfulness": 0.0, "answerRelevancy": 1.0, "contextPrecision": 0} 끝.'
        ]
    )
    settings = _settings(ragas_llm_eval_enabled=True)
    service = RagasEvalService(repo, settings, llm_gateway=gateway)

    await service.evaluate(
        RagasEvalPayload(trace_id="trace-text", question="q", answer="a", contexts=["c"])
    )

    saved = repo.saved[0]
    assert saved.faithfulness == 0.0
    assert saved.answer_relevancy == 1.0
    assert saved.context_precision == 0.0
    assert saved.eval_mode == EVAL_MODE_LLM


@pytest.mark.parametrize(
    "raw_output",
    [
        "점수를 계산할 수 없습니다",
        '{"faithfulness": 0.8, "answerRelevancy": 0.7}',
        '{"faithfulness": true, "answerRelevancy": 0.7, "contextPrecision": 0.6}',
        '{"faithfulness": "0.8", "answerRelevancy": 0.7, "contextPrecision": 0.6}',
        '{"faithfulness": 1.5, "answerRelevancy": 0.7, "contextPrecision": 0.6}',
        '{"faithfulness": -0.1, "answerRelevancy": 0.7, "contextPrecision": 0.6}',
        '{"faithfulness": NaN, "answerRelevancy": 0.7, "contextPrecision": 0.6}',
        '{"faithfulness": Infinity, "answerRelevancy": 0.7, "contextPrecision": 0.6}',
        '{"faithfulness": null, "answerRelevancy": 0.7, "contextPrecision": 0.6}',
    ],
)
async def test_gateway_llm_eval_invalid_json_falls_back_to_heuristic(raw_output: str) -> None:
    repo = FakeRagasEvaluationRepository()
    gateway = _make_gateway_mock(tokens=[raw_output])
    settings = _settings(ragas_llm_eval_enabled=True)
    service = RagasEvalService(repo, settings, llm_gateway=gateway)

    await service.evaluate(
        RagasEvalPayload(
            trace_id="trace-invalid",
            question="korea capital",
            answer="korea capital seoul",
            contexts=["korea capital seoul"],
        )
    )

    assert len(repo.saved) == 1
    saved = repo.saved[0]
    assert saved.eval_mode == EVAL_MODE_HEURISTIC
    assert saved.context_precision == 0.5


async def test_gateway_llm_eval_connection_error_falls_back_to_heuristic() -> None:
    repo = FakeRagasEvaluationRepository()
    gateway = _make_gateway_mock(exc=ConnectionError("gateway down"))
    settings = _settings(ragas_llm_eval_enabled=True)
    service = RagasEvalService(repo, settings, llm_gateway=gateway)

    await service.evaluate(
        RagasEvalPayload(trace_id="trace-err", question="q", answer="a", contexts=["c"])
    )

    assert len(repo.saved) == 1
    assert repo.saved[0].eval_mode == EVAL_MODE_HEURISTIC


async def test_gateway_llm_eval_propagates_cancelled_error() -> None:
    repo = FakeRagasEvaluationRepository()
    gateway = _make_gateway_mock(exc=asyncio.CancelledError())
    settings = _settings(ragas_llm_eval_enabled=True)
    service = RagasEvalService(repo, settings, llm_gateway=gateway)

    with pytest.raises(asyncio.CancelledError):
        await service.evaluate(
            RagasEvalPayload(trace_id="trace-cancel", question="q", answer="a", contexts=["c"])
        )

    assert repo.saved == []


async def test_llm_eval_enabled_without_gateway_falls_back_to_heuristic_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = FakeRagasEvaluationRepository()
    settings = _settings(ragas_llm_eval_enabled=True, openai_api_key="sk-should-not-use")

    with caplog.at_level(logging.WARNING):
        service = RagasEvalService(repo, settings, llm_gateway=None)

    assert any("llm_gateway" in rec.message for rec in caplog.records)

    await service.evaluate(
        RagasEvalPayload(trace_id="trace-nogw", question="q", answer="a", contexts=["c"])
    )

    assert len(repo.saved) == 1
    assert repo.saved[0].eval_mode == EVAL_MODE_HEURISTIC


async def test_explicit_llm_eval_takes_precedence_over_gateway() -> None:
    repo = FakeRagasEvaluationRepository()
    gateway = _make_gateway_mock(
        tokens=['{"faithfulness": 0.1, "answerRelevancy": 0.1, "contextPrecision": 0.1}']
    )

    async def custom_eval(_prompt: str) -> RagasScores:
        return RagasScores(faithfulness=0.95, answer_relevancy=0.96, context_precision=0.97)

    settings = _settings(ragas_llm_eval_enabled=True)
    service = RagasEvalService(repo, settings, llm_eval=custom_eval, llm_gateway=gateway)

    await service.evaluate(
        RagasEvalPayload(trace_id="trace-prec", question="q", answer="a", contexts=["c"])
    )

    gateway.stream.assert_not_called()
    assert repo.saved[0].faithfulness == 0.95
    assert repo.saved[0].eval_mode == EVAL_MODE_LLM
