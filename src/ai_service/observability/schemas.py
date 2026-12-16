from dataclasses import dataclass, field
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

EVAL_MODE_LLM = "llm"
EVAL_MODE_HEURISTIC = "heuristic"
EVAL_MODE_UNKNOWN = "unknown"


@dataclass(frozen=True)
class RagasEvalPayload:
    trace_id: str
    question: str
    answer: str
    contexts: list[str]


@dataclass(frozen=True)
class RagasEvaluation:
    trace_id: str
    question: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    sampled_at: datetime
    answer: str = ""
    contexts: list[str] = field(default_factory=list)
    eval_mode: str = EVAL_MODE_HEURISTIC


@dataclass(frozen=True)
class RagasScores:
    faithfulness: float
    answer_relevancy: float
    context_precision: float


class RagasEvaluationOut(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    trace_id: str = Field(alias="traceId")
    question: str
    faithfulness: float
    answer_relevancy: float = Field(alias="answerRelevancy")
    context_precision: float = Field(alias="contextPrecision")
    sampled_at: datetime = Field(alias="sampledAt")
    answer: str = Field(default="")
    contexts: list[str] = Field(default_factory=list)
    eval_mode: str = Field(default=EVAL_MODE_HEURISTIC, alias="evalMode")

    @classmethod
    def from_domain(cls, evaluation: RagasEvaluation) -> "RagasEvaluationOut":
        return cls(
            traceId=evaluation.trace_id,
            question=evaluation.question,
            faithfulness=evaluation.faithfulness,
            answerRelevancy=evaluation.answer_relevancy,
            contextPrecision=evaluation.context_precision,
            sampledAt=evaluation.sampled_at,
            answer=evaluation.answer,
            contexts=list(evaluation.contexts),
            evalMode=evaluation.eval_mode,
        )


class RagasEvaluationListOut(BaseModel):
    data: list[RagasEvaluationOut]


__all__ = [
    "EVAL_MODE_HEURISTIC",
    "EVAL_MODE_LLM",
    "EVAL_MODE_UNKNOWN",
    "RagasEvalPayload",
    "RagasEvaluation",
    "RagasEvaluationListOut",
    "RagasEvaluationOut",
    "RagasScores",
]
