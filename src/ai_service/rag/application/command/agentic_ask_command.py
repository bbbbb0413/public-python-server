from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from ai_service.rag.schemas import IterationBudget

ProgressCallback = Callable[[dict[str, Any]], Awaitable[None] | None]
ContextsCallback = Callable[[list[str]], Awaitable[None] | None]
CancelCheckCallback = Callable[[], Awaitable[bool] | bool]
SourcesCallback = Callable[[list[dict[str, Any]]], Awaitable[None] | None]
ConfidenceCallback = Callable[[dict[str, Any]], Awaitable[None] | None]
RewrittenQueryCallback = Callable[[str], Awaitable[None] | None]


@dataclass(frozen=True)
class AgenticAskCommand:
    question: str
    budget: IterationBudget
    top_k: int = 5
    tenant: str | None = None
    confidence_threshold: float = 0.8
    user_id: str | None = None
    conversation_history: list[dict[str, str]] | None = None
    use_hyde: bool = False
    on_progress: ProgressCallback | None = None
    session_id: str | None = None
    on_contexts: ContextsCallback | None = None
    is_cancelled: CancelCheckCallback | None = None
    on_sources: SourcesCallback | None = None
    on_confidence: ConfidenceCallback | None = None


