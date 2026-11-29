from datetime import UTC, datetime

from ai_service.rag.schemas import (
    ConversationSession,
    ConversationTurn,
    RestoreProps,
    SessionTurnOut,
    TurnRecord,
    TurnValue,
)


def test_turn_value_rewritten_query_default_none() -> None:
    tv = TurnValue(
        role="assistant",
        content="답변",
        created_at=datetime.now(UTC),
    )
    assert tv.rewritten_query is None


def test_conversation_turn_of_assistant_with_rewritten_query() -> None:
    turn = ConversationTurn.of_assistant(
        content="답변",
        sources=[],
        confidence=0.9,
        missing=[],
        rewritten_query="재작성된 검색어",
    )
    assert turn.rewritten_query == "재작성된 검색어"


def test_conversation_turn_restore_rewritten_query() -> None:
    tv = TurnValue(
        role="assistant",
        content="답변",
        created_at=datetime.now(UTC),
        rewritten_query="복원된 검색어",
    )
    turn = ConversationTurn.restore(tv)
    assert turn.rewritten_query == "복원된 검색어"


def test_conversation_session_append_turn_with_rewritten_query() -> None:
    session = ConversationSession.create("user-1", "첫 질문")
    updated = session.append_turn(
        user_content="질문",
        assistant_content="답변",
        rewritten_query="대화 맥락 재작성 검색어",
    )
    assistant_turn = updated.turns[-1]
    assert assistant_turn.rewritten_query == "대화 맥락 재작성 검색어"


def test_session_turn_out_serialization_with_rewritten_query() -> None:
    turn = ConversationTurn.of_assistant(
        content="답변 내용",
        rewritten_query="재작성 검색어",
    )
    out = SessionTurnOut.from_domain(turn)
    assert out.rewritten_query == "재작성 검색어"
    dumped = out.model_dump(by_alias=True)
    assert dumped["rewrittenQuery"] == "재작성 검색어"


def test_session_turn_out_deserialization_from_alias() -> None:
    data = {
        "role": "assistant",
        "content": "답변",
        "createdAt": datetime.now(UTC).isoformat(),
        "rewrittenQuery": "별칭 역직렬화 검색어",
    }
    out = SessionTurnOut.model_validate(data)
    assert out.rewritten_query == "별칭 역직렬화 검색어"


def test_session_restore_with_turn_record_rewritten_query() -> None:
    props = RestoreProps(
        session_id="session-1",
        user_id="user-1",
        title="세션",
        turns=[
            TurnRecord(
                role="user",
                content="질문",
                created_at=datetime.now(UTC),
            ),
            TurnRecord(
                role="assistant",
                content="답변",
                created_at=datetime.now(UTC),
                rewritten_query="기록된 검색어",
            ),
        ],
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    session = ConversationSession.restore(props)
    assert session.turns[1].rewritten_query == "기록된 검색어"
