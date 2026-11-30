from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from ai_service.rag.repository import ConversationSessionRepository
from ai_service.rag.schemas import ConversationSession, RenameSessionIn
from ai_service.rag.service import SessionNotFoundError, SessionService


def test_conversation_session_with_title() -> None:
    session = ConversationSession.create("user-1", "원래 제목")
    old_updated_at = session.updated_at

    updated = session.with_title("새로운 세션 제목")

    assert updated.title == "새로운 세션 제목"
    assert updated.get_session_id() == session.get_session_id()
    assert updated.get_user_id() == session.get_user_id()
    assert updated.created_at == session.created_at
    assert updated.updated_at >= old_updated_at
    assert updated.is_bookmarked == session.is_bookmarked
    # 원본 세션 불변 유지
    assert session.title == "원래 제목"


def test_rename_session_in_validation() -> None:
    # 1. 정상 제목
    valid_dto = RenameSessionIn(title="2026 복리후생 규정")
    assert valid_dto.title == "2026 복리후생 규정"

    # 2. 1자 제목
    single_char = RenameSessionIn(title="A")
    assert single_char.title == "A"

    # 3. 100자 제목
    hundred_chars = RenameSessionIn(title="가" * 100)
    assert len(hundred_chars.title) == 100

    # 4. 빈 문자열 (min_length=1 위반)
    with pytest.raises(ValidationError):
        RenameSessionIn(title="")

    # 5. 100자 초과 (max_length=100 위반)
    with pytest.raises(ValidationError):
        RenameSessionIn(title="가" * 101)


async def test_session_service_rename_session_success() -> None:
    repo = MagicMock(spec=ConversationSessionRepository)
    session = ConversationSession.create("user-1", "원래 제목")
    repo.find_by_id_for_user = AsyncMock(return_value=session)
    repo.update = AsyncMock(side_effect=lambda s: s)

    service = SessionService(repo)

    result = await service.rename_session(
        session_id=session.get_session_id(),
        user_id="user-1",
        title="  공백이 포함된 새 제목  ",
    )

    assert result.title == "공백이 포함된 새 제목"
    repo.find_by_id_for_user.assert_awaited_once_with(
        session.get_session_id(), "user-1"
    )
    repo.update.assert_awaited_once()
    saved_session = repo.update.await_args[0][0]
    assert saved_session.title == "공백이 포함된 새 제목"


async def test_session_service_rename_session_not_found() -> None:
    repo = MagicMock(spec=ConversationSessionRepository)
    repo.find_by_id_for_user = AsyncMock(return_value=None)
    repo.update = AsyncMock()

    service = SessionService(repo)

    with pytest.raises(SessionNotFoundError):
        await service.rename_session(
            session_id="missing-id",
            user_id="user-1",
            title="새 제목",
        )

    repo.find_by_id_for_user.assert_awaited_once_with("missing-id", "user-1")
    repo.update.assert_not_awaited()


async def test_session_service_rename_session_empty_title_raises_value_error() -> None:
    repo = MagicMock(spec=ConversationSessionRepository)
    session = ConversationSession.create("user-1", "원래 제목")
    repo.find_by_id_for_user = AsyncMock(return_value=session)
    repo.update = AsyncMock()

    service = SessionService(repo)

    with pytest.raises(ValueError, match="세션 제목은 비어 있을 수 없습니다."):
        await service.rename_session(
            session_id=session.get_session_id(),
            user_id="user-1",
            title="    ",
        )

    repo.find_by_id_for_user.assert_awaited_once_with(
        session.get_session_id(), "user-1"
    )
    repo.update.assert_not_awaited()
