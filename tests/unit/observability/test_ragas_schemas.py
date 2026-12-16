from datetime import UTC, datetime

from ai_service.observability.schemas import (
    EVAL_MODE_HEURISTIC,
    EVAL_MODE_LLM,
    EVAL_MODE_UNKNOWN,
    RagasEvaluation,
    RagasEvaluationOut,
)


def test_ragas_evaluation_domain_defaults() -> None:
    eval_item = RagasEvaluation(
        trace_id="t1",
        question="q1",
        faithfulness=0.8,
        answer_relevancy=0.9,
        context_precision=0.7,
        sampled_at=datetime.now(UTC),
    )
    assert eval_item.answer == ""
    assert eval_item.contexts == []
    assert eval_item.eval_mode == EVAL_MODE_HEURISTIC


def test_ragas_evaluation_domain_with_answer_and_contexts() -> None:
    eval_item = RagasEvaluation(
        trace_id="t1",
        question="q1",
        faithfulness=0.8,
        answer_relevancy=0.9,
        context_precision=0.7,
        sampled_at=datetime.now(UTC),
        answer="답변 본문",
        contexts=["컨텍스트 1", "컨텍스트 2"],
        eval_mode=EVAL_MODE_LLM,
    )
    assert eval_item.answer == "답변 본문"
    assert eval_item.contexts == ["컨텍스트 1", "컨텍스트 2"]
    assert eval_item.eval_mode == EVAL_MODE_LLM


def test_ragas_evaluation_out_from_domain() -> None:
    eval_item = RagasEvaluation(
        trace_id="t1",
        question="q1",
        faithfulness=0.8,
        answer_relevancy=0.9,
        context_precision=0.7,
        sampled_at=datetime(2026, 1, 1, tzinfo=UTC),
        answer="답변 본문",
        contexts=["컨텍스트 1", "컨텍스트 2"],
        eval_mode=EVAL_MODE_LLM,
    )
    dto = RagasEvaluationOut.from_domain(eval_item)
    assert dto.answer == "답변 본문"
    assert dto.contexts == ["컨텍스트 1", "컨텍스트 2"]
    assert dto.eval_mode == EVAL_MODE_LLM

    dumped = dto.model_dump(by_alias=True)
    assert dumped["answer"] == "답변 본문"
    assert dumped["contexts"] == ["컨텍스트 1", "컨텍스트 2"]
    assert dumped["evalMode"] == EVAL_MODE_LLM


def test_ragas_evaluation_out_from_domain_unknown_eval_mode() -> None:
    eval_item = RagasEvaluation(
        trace_id="t-legacy",
        question="q-legacy",
        faithfulness=0.5,
        answer_relevancy=0.5,
        context_precision=0.5,
        sampled_at=datetime(2026, 1, 1, tzinfo=UTC),
        eval_mode=EVAL_MODE_UNKNOWN,
    )
    dto = RagasEvaluationOut.from_domain(eval_item)
    assert dto.eval_mode == EVAL_MODE_UNKNOWN
    assert dto.model_dump(by_alias=True)["evalMode"] == "unknown"
