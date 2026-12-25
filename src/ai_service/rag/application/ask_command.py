from dataclasses import dataclass

from ai_service.rag.application.command.agentic_ask_command import (
    CancelCheckCallback,
    ConfidenceCallback,
    ContextsCallback,
    ProgressCallback,
    RewrittenQueryCallback,
    SourcesCallback,
)


@dataclass(frozen=True)
class AskCommand:
    question: str
    top_k: int = 15
    tenant: str | None = None
    use_hyde: bool = False
    user_id: str | None = None
    conversation_history: list[dict[str, str]] | None = None
    session_id: str | None = None
    on_progress: ProgressCallback | None = None
    on_contexts: ContextsCallback | None = None
    is_cancelled: CancelCheckCallback | None = None
    on_sources: SourcesCallback | None = None
    on_confidence: ConfidenceCallback | None = None
    on_rewritten_query: RewrittenQueryCallback | None = None
