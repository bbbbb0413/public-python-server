from datetime import UTC, datetime

import pytest
from httpx import ASGITransport, AsyncClient

from ai_service.main import app
from ai_service.observability.dependencies import get_ragas_evaluation_repository
from ai_service.observability.schemas import (
    EVAL_MODE_HEURISTIC,
    EVAL_MODE_LLM,
    EVAL_MODE_UNKNOWN,
    RagasEvaluation,
)
from tests.unit.observability.fakes import FakeRagasEvaluationRepository


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.clear()


async def test_get_evals_returns_camel_case_payload() -> None:
    repo = FakeRagasEvaluationRepository()
    repo.saved.append(
        RagasEvaluation(
            trace_id="t1",
            question="q",
            faithfulness=0.5,
            answer_relevancy=0.6,
            context_precision=0.5,
            sampled_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
    )
    app.dependency_overrides[get_ragas_evaluation_repository] = lambda: repo

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/observability/ragas-evals")

    assert response.status_code == 200
    body = response.json()
    assert body["data"][0]["traceId"] == "t1"
    assert body["data"][0]["answerRelevancy"] == 0.6
    assert body["data"][0]["answer"] == ""
    assert body["data"][0]["contexts"] == []


async def test_get_evals_includes_answer_and_contexts() -> None:
    repo = FakeRagasEvaluationRepository()
    repo.saved.append(
        RagasEvaluation(
            trace_id="t2",
            question="지식 질문",
            faithfulness=0.8,
            answer_relevancy=0.9,
            context_precision=0.7,
            sampled_at=datetime(2026, 1, 2, tzinfo=UTC),
            answer="상세 답변",
            contexts=["컨텍스트 1", "컨텍스트 2"],
        )
    )
    app.dependency_overrides[get_ragas_evaluation_repository] = lambda: repo

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/observability/ragas-evals")

    assert response.status_code == 200
    body = response.json()
    assert body["data"][0]["traceId"] == "t2"
    assert body["data"][0]["answer"] == "상세 답변"
    assert body["data"][0]["contexts"] == ["컨텍스트 1", "컨텍스트 2"]
    assert body["data"][0]["evalMode"] == EVAL_MODE_HEURISTIC


async def test_get_evals_serializes_eval_mode_for_llm_heuristic_and_legacy_unknown() -> None:
    repo = FakeRagasEvaluationRepository()
    repo.saved.extend(
        [
            RagasEvaluation(
                trace_id="t-llm",
                question="신규 LLM 평가 질문",
                faithfulness=0.92,
                answer_relevancy=0.88,
                context_precision=0.81,
                sampled_at=datetime(2026, 1, 3, tzinfo=UTC),
                answer="LLM 평가 답변",
                contexts=["원문 부모 컨텍스트"],
                eval_mode=EVAL_MODE_LLM,
            ),
            RagasEvaluation(
                trace_id="t-legacy",
                question="과거 문서 질문",
                faithfulness=0.5,
                answer_relevancy=0.5,
                context_precision=0.5,
                sampled_at=datetime(2026, 1, 1, tzinfo=UTC),
                eval_mode=EVAL_MODE_UNKNOWN,
            ),
        ]
    )
    app.dependency_overrides[get_ragas_evaluation_repository] = lambda: repo

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/observability/ragas-evals")

    assert response.status_code == 200
    body = response.json()
    assert len(body["data"]) == 2
    assert body["data"][0]["traceId"] == "t-llm"
    assert body["data"][0]["evalMode"] == "llm"
    assert body["data"][1]["traceId"] == "t-legacy"
    assert body["data"][1]["evalMode"] == "unknown"
