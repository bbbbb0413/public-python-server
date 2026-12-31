from dataclasses import dataclass

from ai_service.rag.application.command.agentic_ask_command import CancelCheckCallback


@dataclass(frozen=True)
class HybridSearchCommand:
    question: str
    top_k: int = 5
    use_hyde: bool = False
    is_cancelled: CancelCheckCallback | None = None

    @property
    def query(self) -> str:
        return self.question


__all__ = ["HybridSearchCommand"]
