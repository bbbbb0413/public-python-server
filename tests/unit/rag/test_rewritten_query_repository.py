from datetime import UTC, datetime

from ai_service.rag.repository import ConversationSessionRepository
from ai_service.rag.schemas import ConversationSession


def test_repository_to_record_serializes_rewritten_query() -> None:
    session = ConversationSession.create("user-1", "첫 질문")
    updated = session.append_turn(
        user_content="질문",
        assistant_content="답변",
        rewritten_query="재작성된 검색 질문",
    )
    record = ConversationSessionRepository._to_record(updated)
    assistant_record = record["turns"][1]
    assert assistant_record["rewrittenQuery"] == "재작성된 검색 질문"


def test_repository_to_record_omits_rewritten_query_when_none() -> None:
    session = ConversationSession.create("user-1", "첫 질문")
    updated = session.append_turn(
        user_content="질문",
        assistant_content="답변",
        rewritten_query=None,
    )
    record = ConversationSessionRepository._to_record(updated)
    assistant_record = record["turns"][1]
    assert "rewrittenQuery" not in assistant_record


def test_repository_to_domain_deserializes_rewritten_query() -> None:
    now = datetime.now(UTC)
    record = {
        "sessionId": "session-1",
        "userId": "user-1",
        "title": "질문",
        "turns": [
            {
                "role": "user",
                "content": "질문",
                "createdAt": now,
            },
            {
                "role": "assistant",
                "content": "답변",
                "createdAt": now,
                "rewrittenQuery": "복원된 재작성 질의",
            },
        ],
        "createdAt": now,
        "updatedAt": now,
        "isBookmarked": False,
    }
    session = ConversationSessionRepository._to_domain(record)
    assert session.turns[1].rewritten_query == "복원된 재작성 질의"


def test_repository_to_domain_backward_compatibility_without_rewritten_query() -> None:
    now = datetime.now(UTC)
    record = {
        "sessionId": "session-1",
        "userId": "user-1",
        "title": "질문",
        "turns": [
            {
                "role": "user",
                "content": "질문",
                "createdAt": now,
            },
            {
                "role": "assistant",
                "content": "답변",
                "createdAt": now,
            },
        ],
        "createdAt": now,
        "updatedAt": now,
        "isBookmarked": False,
    }
    session = ConversationSessionRepository._to_domain(record)
    assert session.turns[1].rewritten_query is None
