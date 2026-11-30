from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from ai_service.feedback.dependencies import get_answer_feedback_repository
from ai_service.feedback.repository import AnswerFeedbackRepository
from ai_service.main import app
from ai_service.rag.dependencies import (
    get_bookmark_repository,
    get_conversation_session_repository,
)
from ai_service.rag.repository import BookmarkRepository, ConversationSessionRepository
from ai_service.rag.schemas import (
    ConversationSession,
    RenameSessionIn,
    RestoreProps,
    TurnRecord,
)


@pytest.fixture(autouse=True)
def _setup_dependencies():
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_id_for_user = AsyncMock(return_value=None)
    session_repo_mock.update = AsyncMock(side_effect=lambda s: s)
    app.dependency_overrides[get_conversation_session_repository] = lambda: session_repo_mock

    bookmark_repo_mock = MagicMock(spec=BookmarkRepository)
    bookmark_repo_mock.delete_by_session_for_user = AsyncMock(return_value=0)
    app.dependency_overrides[get_bookmark_repository] = lambda: bookmark_repo_mock

    feedback_repo_mock = MagicMock(spec=AnswerFeedbackRepository)
    feedback_repo_mock.delete_by_session_for_user = AsyncMock(return_value=0)
    app.dependency_overrides[get_answer_feedback_repository] = lambda: feedback_repo_mock

    yield
    app.dependency_overrides.clear()


@pytest.fixture
def sample_session() -> ConversationSession:
    now = datetime.now(UTC)
    props = RestoreProps(
        session_id="sess-qa-1",
        user_id="user-owner",
        title="입사 안내 문의",
        turns=[
            TurnRecord(role="user", content="입사 첫날 준비물은?", created_at=now),
            TurnRecord(role="assistant", content="신분증과 통장 사본입니다.", created_at=now),
        ],
        created_at=now,
        updated_at=now,
        is_bookmarked=True,
    )
    return ConversationSession.restore(props)


def _make_repo() -> tuple[ConversationSessionRepository, MagicMock]:
    repo = ConversationSessionRepository.__new__(ConversationSessionRepository)
    collection = MagicMock()
    repo._collection = collection
    return repo, collection


@pytest.mark.asyncio
async def test_acceptance_criteria_1_rename_session_success(
    sample_session: ConversationSession,
) -> None:
    """수용 기준 1 검증:
    Given 사용자가 대화 세션 목록에서 기존 세션("입사 안내 문의")을 보유하고 있을 때
    When 해당 세션의 제목을 "2026 복리후생 규정"으로 수정 요청하면
         (PATCH /rag/sessions/{sessionId}/title?userId={userId})
    Then 200 OK와 함께 수정된 세션 정보가 반환되고, 새 제목 및 수정일시가 DB에 영속화된다.
    """
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=sample_session)
    repo_mock.update = AsyncMock(side_effect=lambda s: s)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.patch(
            f"/rag/sessions/{sample_session.get_session_id()}/title?userId=user-owner",
            json={"title": "2026 복리후생 규정"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["sessionId"] == sample_session.get_session_id()
    assert body["title"] == "2026 복리후생 규정"
    assert body["isBookmarked"] is True
    assert "updatedAt" in body

    repo_mock.find_by_id_for_user.assert_awaited_once_with("sess-qa-1", "user-owner")
    repo_mock.update.assert_awaited_once()
    saved = repo_mock.update.await_args[0][0]
    assert saved.title == "2026 복리후생 규정"
    assert saved.updated_at >= sample_session.updated_at


@pytest.mark.asyncio
async def test_acceptance_criteria_2_rename_session_other_user_forbidden(
    sample_session: ConversationSession,
) -> None:
    """수용 기준 2 검증:
    Given 타인의 sessionId로 세션 제목 변경 API를 직접 호출할 때 (경계 케이스)
    When 게이트웨이 및 Python 백엔드에서 요청을 처리하면
    Then 소유자 검증(userId)이 실패하여 404 Not Found 에러가 반환되고 세션은 변경되지 않는다.
    """
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=None)
    repo_mock.update = AsyncMock()
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.patch(
            f"/rag/sessions/{sample_session.get_session_id()}/title?userId=other-user",
            json={"title": "해킹 시도 제목"},
        )

    assert response.status_code == 404
    body = response.json()
    assert body["detail"] == "대화 세션을 찾을 수 없습니다."
    repo_mock.find_by_id_for_user.assert_awaited_once_with("sess-qa-1", "other-user")
    repo_mock.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_acceptance_criteria_3_rename_session_whitespace_only_returns_400(
    sample_session: ConversationSession,
) -> None:
    """수용 기준 3 검증 (경계 케이스: 공백 문자열 방어):
    Given 세션 제목 수정 요청에 공백만 있는 문자열이 전달될 때
    When API 엔드포인트(PATCH /rag/sessions/{sessionId}/title)가 요청을 수신하면
    Then 서비스 빈 문자열 방어(ValueError)에 의해 400이 반환되고 DB 업데이트는 실행되지 않는다.
    """
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=sample_session)
    repo_mock.update = AsyncMock()
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.patch(
            f"/rag/sessions/{sample_session.get_session_id()}/title?userId=user-owner",
            json={"title": "    "},
        )

    assert response.status_code == 400
    body = response.json()
    assert body["detail"] == "세션 제목은 비어 있을 수 없습니다."
    repo_mock.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_acceptance_criteria_4_rename_session_trims_whitespace(
    sample_session: ConversationSession,
) -> None:
    """수용 기준 4 검증 (앞뒤 공백 정제):
    Given 세션 제목 앞뒤에 공백이 포함된 입력("  보안 가이드라인  ")이 주어질 때
    When API 엔드포인트로 제목 수정을 요청하면
    Then 앞뒤 공백이 제거된 "보안 가이드라인"으로 정제되어 DB에 저장되고 200 OK로 반환된다.
    """
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=sample_session)
    repo_mock.update = AsyncMock(side_effect=lambda s: s)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.patch(
            f"/rag/sessions/{sample_session.get_session_id()}/title?userId=user-owner",
            json={"title": "  보안 가이드라인  "},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["title"] == "보안 가이드라인"
    saved = repo_mock.update.await_args[0][0]
    assert saved.title == "보안 가이드라인"


@pytest.mark.asyncio
async def test_acceptance_criteria_5_length_boundaries() -> None:
    """수용 기준 5 검증 (경계 케이스: 1자 이상 100자 이하):
    Given 제목의 길이가 1자, 100자, 101자 또는 0자일 때
    When DTO 및 API 검증을 수행하면
    Then 1자와 100자는 유효하고, 0자와 101자는 422 Unprocessable Entity로 거부된다.
    """
    # 1. DTO 검증
    valid_min = RenameSessionIn(title="A")
    assert valid_min.title == "A"

    valid_max = RenameSessionIn(title="A" * 100)
    assert len(valid_max.title) == 100

    with pytest.raises(ValidationError):
        RenameSessionIn(title="")

    with pytest.raises(ValidationError):
        RenameSessionIn(title="A" * 101)

    # 2. API 엔드포인트 검증
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 101자 요청 -> 422
        res_overflow = await client.patch(
            "/rag/sessions/sess-1/title?userId=user-owner",
            json={"title": "A" * 101},
        )
        assert res_overflow.status_code == 422

        # 0자 빈 문자열 요청 -> 422
        res_empty = await client.patch(
            "/rag/sessions/sess-1/title?userId=user-owner",
            json={"title": ""},
        )
        assert res_empty.status_code == 422


@pytest.mark.asyncio
async def test_acceptance_criteria_6_repository_update_query_includes_title(
    sample_session: ConversationSession,
) -> None:
    """수용 기준 6 검증 (MongoDB update 영속화 검증):
    Given ConversationSessionRepository에 변경된 제목의 세션이 전달될 때
    When repo.update가 실행되면
    Then MongoDB collection.update_one의 $set 연산자에 title이 정확히 포함되어 실행된다.
    """
    repo, collection = _make_repo()
    collection.update_one = AsyncMock()

    updated_session = sample_session.with_title("2026 복리후생 규정")
    await repo.update(updated_session)

    collection.update_one.assert_awaited_once_with(
        {"sessionId": sample_session.get_session_id()},
        {
            "$set": {
                "title": "2026 복리후생 규정",
                "turns": [
                    {
                        "role": t.role,
                        "content": t.content,
                        "createdAt": t.created_at,
                    }
                    for t in sample_session.turns
                ],
                "updatedAt": updated_session.updated_at,
                "isBookmarked": True,
            }
        },
    )
