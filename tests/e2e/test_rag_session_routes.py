from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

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
    RestoreProps,
    TurnRecord,
)


@pytest.fixture(autouse=True)
def _clear_overrides():
    bookmark_repo_mock = MagicMock(spec=BookmarkRepository)
    bookmark_repo_mock.delete_by_session_for_user = AsyncMock(return_value=0)
    app.dependency_overrides[get_bookmark_repository] = lambda: bookmark_repo_mock

    feedback_repo_mock = MagicMock(spec=AnswerFeedbackRepository)
    feedback_repo_mock.delete_by_session_for_user = AsyncMock(return_value=0)
    app.dependency_overrides[get_answer_feedback_repository] = lambda: feedback_repo_mock
    yield
    app.dependency_overrides.clear()



async def test_get_session_returns_turns_with_metadata() -> None:
    now = datetime.now(UTC)
    sources: list[dict[str, Any]] = [
        {
            "fileName": "refund.pdf",
            "chunkIndex": 0,
            "documentId": "doc-1",
            "snippet": "환불 규정 본문",
        },
        {
            "fileName": "terms.pdf",
            "chunkIndex": 1,
            "documentId": "doc-2",
            "snippet": "이용약관",
        },
    ]
    props = RestoreProps(
        session_id="session-meta-123",
        user_id="user-1",
        title="메타데이터 세션",
        turns=[
            TurnRecord(role="user", content="환불 규정 질문", created_at=now),
            TurnRecord(
                role="assistant",
                content="환불 가능합니다.",
                created_at=now,
                sources=sources,
                confidence=0.92,
                missing=["예외 규정"],
                iterations=2,
            ),
        ],
        created_at=now,
        updated_at=now,
    )
    session = ConversationSession.restore(props)

    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=session)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions/session-meta-123?userId=user-1")

    assert response.status_code == 200
    body = response.json()
    assert body["sessionId"] == "session-meta-123"
    assert len(body["turns"]) == 2
    assert body["turns"][0]["role"] == "user"
    assert body["turns"][0]["sources"] is None
    assert body["turns"][0]["confidence"] is None
    assert body["turns"][0]["missing"] is None
    assert body["turns"][0]["iterations"] is None

    assert body["turns"][1]["role"] == "assistant"
    assert body["turns"][1]["content"] == "환불 가능합니다."
    assert body["turns"][1]["sources"] == sources
    assert body["turns"][1]["confidence"] == 0.92
    assert body["turns"][1]["missing"] == ["예외 규정"]
    assert body["turns"][1]["iterations"] == 2


async def test_get_session_returns_turns_with_refined_queries() -> None:
    now = datetime.now(UTC)
    props = RestoreProps(
        session_id="session-refined-123",
        user_id="user-1",
        title="정제 쿼리 세션",
        turns=[
            TurnRecord(role="user", content="복합 질문", created_at=now),
            TurnRecord(
                role="assistant",
                content="종합 답변입니다.",
                created_at=now,
                confidence=0.88,
                missing=[],
                iterations=2,
                refined_queries=["보완 검색 쿼리 1", "보완 검색 쿼리 2"],
            ),
        ],
        created_at=now,
        updated_at=now,
    )
    session = ConversationSession.restore(props)

    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=session)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions/session-refined-123?userId=user-1")

    assert response.status_code == 200
    body = response.json()
    assert body["sessionId"] == "session-refined-123"
    assert len(body["turns"]) == 2
    assert body["turns"][0]["refinedQueries"] is None
    assert body["turns"][1]["refinedQueries"] == ["보완 검색 쿼리 1", "보완 검색 쿼리 2"]


async def test_get_session_returns_turns_with_empty_refined_queries() -> None:
    now = datetime.now(UTC)
    props = RestoreProps(
        session_id="session-empty-refined-123",
        user_id="user-1",
        title="1회차 성공 세션",
        turns=[
            TurnRecord(role="user", content="단순/1회차 질문", created_at=now),
            TurnRecord(
                role="assistant",
                content="1회차 만족 답변입니다.",
                created_at=now,
                confidence=0.95,
                missing=[],
                iterations=1,
                refined_queries=[],
            ),
        ],
        created_at=now,
        updated_at=now,
    )
    session = ConversationSession.restore(props)

    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=session)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions/session-empty-refined-123?userId=user-1")

    assert response.status_code == 200
    body = response.json()
    assert body["sessionId"] == "session-empty-refined-123"
    assert len(body["turns"]) == 2
    assert body["turns"][0]["refinedQueries"] is None
    assert body["turns"][1]["refinedQueries"] == []


async def test_get_session_with_zero_confidence_and_ungrounded_warning() -> None:
    now = datetime.now(UTC)
    props = RestoreProps(
        session_id="session-zero-conf-123",
        user_id="user-1",
        title="근거 없는 답변 세션",
        turns=[
            TurnRecord(role="user", content="관련 없는 질문", created_at=now),
            TurnRecord(
                role="assistant",
                content="일반 지식 기반 답변입니다.",
                created_at=now,
                sources=None,
                confidence=0.0,
                missing=["관련 지식베이스 문서를 찾지 못함"],
            ),
        ],
        created_at=now,
        updated_at=now,
    )
    session = ConversationSession.restore(props)

    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=session)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions/session-zero-conf-123?userId=user-1")

    assert response.status_code == 200
    body = response.json()
    assert body["sessionId"] == "session-zero-conf-123"
    assert len(body["turns"]) == 2
    assert body["turns"][1]["role"] == "assistant"
    assert body["turns"][1]["content"] == "일반 지식 기반 답변입니다."
    assert body["turns"][1]["sources"] is None
    assert body["turns"][1]["confidence"] == 0.0
    assert body["turns"][1]["missing"] == ["관련 지식베이스 문서를 찾지 못함"]
    assert body["turns"][1]["iterations"] is None


async def test_get_session_legacy_data_returns_none_metadata() -> None:
    now = datetime.now(UTC)
    legacy_sources = [
        {"fileName": "legacy.pdf", "chunkIndex": 0, "documentId": "doc-old", "snippet": "과거 문서"}
    ]
    legacy_mongo_doc: dict[str, Any] = {
        "sessionId": "session-legacy-123",
        "userId": "user-1",
        "title": "레거시 세션",
        "turns": [
            {"role": "user", "content": "질문", "createdAt": now},
            {
                "role": "assistant",
                "content": "답변",
                "createdAt": now,
                "sources": legacy_sources,
                "confidence": 0.87,
                "missing": [],
            },
            {"role": "assistant", "content": "초기 레거시 답변", "createdAt": now},
        ],
        "createdAt": now,
        "updatedAt": now,
    }
    session = ConversationSessionRepository._to_domain(legacy_mongo_doc)

    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=session)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions/session-legacy-123?userId=user-1")

    assert response.status_code == 200
    body = response.json()
    assert body["sessionId"] == "session-legacy-123"
    assert len(body["turns"]) == 3
    assert body["turns"][0]["iterations"] is None
    assert body["turns"][1]["content"] == "답변"
    assert body["turns"][1]["sources"] == legacy_sources
    assert body["turns"][1]["confidence"] == 0.87
    assert body["turns"][1]["missing"] == []
    assert body["turns"][1]["iterations"] is None
    assert body["turns"][2]["sources"] is None
    assert body["turns"][2]["confidence"] is None
    assert body["turns"][2]["missing"] is None
    assert body["turns"][2]["iterations"] is None


async def test_get_session_not_found_returns_404() -> None:
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=None)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions/non-existent?userId=user-1")

    assert response.status_code == 404


async def test_get_session_requires_user_id() -> None:
    """userId 없이 세션을 열 수 없다. 게이트웨이가 반드시 채워 보내야 한다."""
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions/session-meta-123")

    assert response.status_code == 422


async def test_get_session_of_another_user_is_indistinguishable_from_missing() -> None:
    """남의 세션과 없는 세션이 같은 404 여야 세션 존재 여부가 새지 않는다."""
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    # 소유권 조건이 쿼리에 있으므로 남의 세션은 애초에 None 으로 돌아온다.
    repo_mock.find_by_id_for_user = AsyncMock(return_value=None)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        other = await client.get("/rag/sessions/session-meta-123?userId=침입자")
        missing = await client.get("/rag/sessions/없는-세션?userId=침입자")

    assert other.status_code == missing.status_code == 404
    assert other.json() == missing.json()
    repo_mock.find_by_id_for_user.assert_awaited_with("없는-세션", "침입자")


async def test_delete_session_scopes_to_owner() -> None:
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.delete_by_id_for_user = AsyncMock(return_value=True)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.delete("/rag/sessions/session-1?userId=user-1")

    assert response.status_code == 204
    repo_mock.delete_by_id_for_user.assert_awaited_once_with("session-1", "user-1")


async def test_delete_session_cascades_bookmarks_and_feedback() -> None:
    from ai_service.feedback.dependencies import get_answer_feedback_repository
    from ai_service.rag.dependencies import get_bookmark_repository

    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.delete_by_id_for_user = AsyncMock(return_value=True)

    bookmark_repo_mock = MagicMock()
    bookmark_repo_mock.delete_by_session_for_user = AsyncMock(return_value=2)

    feedback_repo_mock = MagicMock()
    feedback_repo_mock.delete_by_session_for_user = AsyncMock(return_value=3)

    app.dependency_overrides[get_conversation_session_repository] = lambda: session_repo_mock
    app.dependency_overrides[get_bookmark_repository] = lambda: bookmark_repo_mock
    app.dependency_overrides[get_answer_feedback_repository] = lambda: feedback_repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.delete("/rag/sessions/session-123?userId=user-1")

    assert response.status_code == 204
    session_repo_mock.delete_by_id_for_user.assert_awaited_once_with("session-123", "user-1")
    bookmark_repo_mock.delete_by_session_for_user.assert_awaited_once_with("session-123", "user-1")
    feedback_repo_mock.delete_by_session_for_user.assert_awaited_once_with("session-123", "user-1")



async def test_delete_session_of_another_user_returns_404() -> None:
    """지운 것이 없으면 204 로 성공한 척하지 않는다."""
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.delete_by_id_for_user = AsyncMock(return_value=False)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.delete("/rag/sessions/남의-세션?userId=침입자")

    assert response.status_code == 404


async def test_get_sessions_list_passes_keyword_and_pagination() -> None:
    now = datetime.now(UTC)
    session = ConversationSession.restore(
        RestoreProps(
            session_id="session-1",
            user_id="user-1",
            title="매출 보고서 분석",
            turns=[TurnRecord(role="user", content="질문", created_at=now)],
            created_at=now,
            updated_at=now,
        )
    )
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_user_id = AsyncMock(return_value=[session])
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions?userId=user-1&page=2&limit=5&keyword=매출")

    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["sessionId"] == "session-1"
    assert body[0]["title"] == "매출 보고서 분석"
    repo_mock.find_by_user_id.assert_awaited_once_with("user-1", 2, 5, "매출")


async def test_get_sessions_list_empty_result_returns_empty_list() -> None:
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_user_id = AsyncMock(return_value=[])
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/rag/sessions?userId=user-1&keyword=존재하지않는제목"
        )

    assert response.status_code == 200
    assert response.json() == []
    repo_mock.find_by_user_id.assert_awaited_once_with("user-1", 1, 10, "존재하지않는제목")


async def test_get_sessions_list_passes_q_param_and_returns_is_bookmarked() -> None:
    now = datetime.now(UTC)
    session = ConversationSession.restore(
        RestoreProps(
            session_id="session-1",
            user_id="user-1",
            title="매출 보고서 분석",
            turns=[TurnRecord(role="user", content="질문", created_at=now)],
            created_at=now,
            updated_at=now,
            is_bookmarked=True,
        )
    )
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_user_id = AsyncMock(return_value=[session])
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions?userId=user-1&page=1&limit=50&q=매출")

    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["sessionId"] == "session-1"
    assert body[0]["title"] == "매출 보고서 분석"
    assert body[0]["isBookmarked"] is True
    repo_mock.find_by_user_id.assert_awaited_once_with("user-1", 1, 50, "매출")


async def test_patch_session_bookmark_sets_explicit_and_toggles() -> None:
    now = datetime.now(UTC)
    current = ConversationSession.restore(
        RestoreProps(
            session_id="session-1",
            user_id="user-1",
            title="북마크 테스트",
            turns=[],
            created_at=now,
            updated_at=now,
            is_bookmarked=False,
        )
    )
    repo_mock = MagicMock(spec=ConversationSessionRepository)

    async def _find_current(_session_id: str, _user_id: str) -> ConversationSession:
        return current

    async def _save_updated(updated: ConversationSession) -> ConversationSession:
        nonlocal current
        current = updated
        return updated

    repo_mock.find_by_id_for_user = AsyncMock(side_effect=_find_current)
    repo_mock.update = AsyncMock(side_effect=_save_updated)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res_explicit = await client.patch(
            "/rag/sessions/session-1/bookmark?userId=user-1",
            json={"bookmarked": True},
        )
        res_toggle_off = await client.patch(
            "/rag/sessions/session-1/bookmark?userId=user-1",
        )
        res_toggle_on = await client.patch(
            "/rag/sessions/session-1/bookmark?userId=user-1",
        )

    assert res_explicit.status_code == 200
    assert res_explicit.json() == {"sessionId": "session-1", "bookmarked": True}
    assert res_toggle_off.status_code == 200
    assert res_toggle_off.json() == {"sessionId": "session-1", "bookmarked": False}
    assert res_toggle_on.status_code == 200
    assert res_toggle_on.json() == {"sessionId": "session-1", "bookmarked": True}


async def test_get_sessions_list_prioritizes_keyword_over_q_and_handles_legacy_doc() -> None:
    now = datetime.now(UTC)
    legacy_mongo_doc: dict[str, Any] = {
        "sessionId": "session-legacy-1",
        "userId": "user-1",
        "title": "매출 레거시 문서",
        "turns": [{"role": "user", "content": "질문", "createdAt": now}],
        "createdAt": now,
        "updatedAt": now,
    }
    legacy_session = ConversationSessionRepository._to_domain(legacy_mongo_doc)
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_user_id = AsyncMock(return_value=[legacy_session])
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/rag/sessions?userId=user-1&keyword=우선키워드&q=후순위키워드"
        )

    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["sessionId"] == "session-legacy-1"
    assert body[0]["isBookmarked"] is False
    repo_mock.find_by_user_id.assert_awaited_once_with("user-1", 1, 10, "우선키워드")


async def test_bookmark_routes_require_user_id() -> None:
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        patch_res = await client.patch("/rag/sessions/session-1/bookmark")
        post_res = await client.post("/rag/sessions/session-1/bookmark")
        delete_res = await client.delete("/rag/sessions/session-1/bookmark")

    assert patch_res.status_code == 422
    assert post_res.status_code == 422
    assert delete_res.status_code == 422



async def test_post_and_delete_session_bookmark() -> None:
    now = datetime.now(UTC)
    session = ConversationSession.restore(
        RestoreProps(
            session_id="session-1",
            user_id="user-1",
            title="북마크 등록/해제",
            turns=[],
            created_at=now,
            updated_at=now,
            is_bookmarked=False,
        )
    )
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=session)
    repo_mock.update = AsyncMock(side_effect=lambda s: s)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        post_res = await client.post("/rag/sessions/session-1/bookmark?userId=user-1")
        delete_res = await client.delete("/rag/sessions/session-1/bookmark?userId=user-1")

    assert post_res.status_code == 200
    assert post_res.json() == {"sessionId": "session-1", "bookmarked": True}
    assert delete_res.status_code == 204


async def test_bookmark_routes_return_indistinguishable_404_for_other_or_missing_session() -> None:
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=None)
    repo_mock.update = AsyncMock()
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        patch_res = await client.patch(
            "/rag/sessions/other-session/bookmark?userId=user-1",
            json={"bookmarked": True},
        )
        post_res = await client.post("/rag/sessions/other-session/bookmark?userId=user-1")
        delete_res = await client.delete("/rag/sessions/missing-session/bookmark?userId=user-1")

    assert patch_res.status_code == 404
    assert post_res.status_code == 404
    assert delete_res.status_code == 404
    assert patch_res.json() == {"detail": "대화 세션을 찾을 수 없습니다."}
    assert post_res.json() == patch_res.json()
    assert delete_res.json() == patch_res.json()
    repo_mock.update.assert_not_awaited()


async def test_get_session_returns_is_cancelled_field() -> None:
    now = datetime.now(UTC)
    props = RestoreProps(
        session_id="session-cancel-detail",
        user_id="user-1",
        title="중단된 세션 상세",
        turns=[
            TurnRecord(role="user", content="질문입니다", created_at=now),
            TurnRecord(
                role="assistant",
                content="답변 생성이 중단되었습니다.",
                created_at=now,
                is_cancelled=True,
            ),
            TurnRecord(
                role="assistant",
                content="기존 레거시 완료 답변",
                created_at=now,
                is_cancelled=False,
            ),
        ],
        created_at=now,
        updated_at=now,
    )
    session = ConversationSession.restore(props)

    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=session)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions/session-cancel-detail?userId=user-1")

    assert response.status_code == 200
    body = response.json()
    assert body["sessionId"] == "session-cancel-detail"
    assert len(body["turns"]) == 3
    assert body["turns"][0]["isCancelled"] is False
    assert body["turns"][1]["isCancelled"] is True
    assert body["turns"][1]["content"] == "답변 생성이 중단되었습니다."
    assert body["turns"][2]["isCancelled"] is False


async def test_get_session_detail_handles_legacy_mongodb_document_without_iscancelled() -> None:
    """수용 기준 1: Given 중단 플래그가 없는 기존 대화 세션 데이터가 MongoDB에 저장되어 있을 때
    When GET /rag/sessions/:sessionId로 세션 상세를 조회하면
    Then 모든 턴의 isCancelled 필드가 false로 기본 반환되고 오류 없이 정상 응답한다.
    """
    now = datetime.now(UTC)
    legacy_mongo_doc: dict[str, Any] = {
        "sessionId": "legacy-session-ac1",
        "userId": "user-1",
        "title": "레거시 대화 세션",
        "turns": [
            {"role": "user", "content": "레거시 질문 1", "createdAt": now},
            {"role": "assistant", "content": "레거시 답변 1", "createdAt": now},
            {"role": "user", "content": "레거시 질문 2", "createdAt": now},
            {"role": "assistant", "content": "레거시 답변 2", "createdAt": now},
        ],
        "createdAt": now,
        "updatedAt": now,
    }
    legacy_session = ConversationSessionRepository._to_domain(legacy_mongo_doc)

    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=legacy_session)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions/legacy-session-ac1?userId=user-1")

    assert response.status_code == 200
    body = response.json()
    assert body["sessionId"] == "legacy-session-ac1"
    assert len(body["turns"]) == 4
    for turn in body["turns"]:
        assert "isCancelled" in turn
        assert turn["isCancelled"] is False


async def test_get_sessions_with_keyword_returns_snippet_from_turn_content() -> None:
    now = datetime.now(UTC)
    session = ConversationSession.restore(
        RestoreProps(
            session_id="session-welfare-1",
            user_id="user-1",
            title="회사 복지 제도",
            turns=[
                TurnRecord(role="user", content="복지 제도가 어떻게 되나요?", created_at=now),
                TurnRecord(
                    role="assistant",
                    content="연차 유급휴가는 입사 1년 후 15일 부여됩니다.",
                    created_at=now,
                ),
            ],
            created_at=now,
            updated_at=now,
        )
    )
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_user_id = AsyncMock(return_value=[session])
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions?userId=user-1&keyword=유급휴가")

    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["sessionId"] == "session-welfare-1"
    assert body[0]["title"] == "회사 복지 제도"
    assert "snippet" in body[0]
    assert body[0]["snippet"] is not None
    assert "유급휴가" in body[0]["snippet"]
    repo_mock.find_by_user_id.assert_awaited_once_with("user-1", 1, 10, "유급휴가")


async def test_get_sessions_without_keyword_returns_snippet_none() -> None:
    now = datetime.now(UTC)
    session = ConversationSession.restore(
        RestoreProps(
            session_id="session-general-1",
            user_id="user-1",
            title="일반 대화",
            turns=[
                TurnRecord(role="user", content="안녕", created_at=now),
                TurnRecord(role="assistant", content="안녕하세요!", created_at=now),
            ],
            created_at=now,
            updated_at=now,
        )
    )
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_user_id = AsyncMock(return_value=[session])
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions?userId=user-1")

    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["sessionId"] == "session-general-1"
    assert body[0]["snippet"] is None


async def test_get_sessions_special_character_keyword_and_owner_isolation() -> None:
    now = datetime.now(UTC)
    session = ConversationSession.restore(
        RestoreProps(
            session_id="session-user1-special",
            user_id="user-1",
            title="특수문자 질의",
            turns=[
                TurnRecord(
                    role="assistant",
                    content="쿠폰 코드 [긴급] $100 적용 완료되었습니다.",
                    created_at=now,
                ),
            ],
            created_at=now,
            updated_at=now,
        )
    )
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_user_id = AsyncMock(return_value=[session])
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/rag/sessions?userId=user-1&keyword=[긴급] $100"
        )

    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["sessionId"] == "session-user1-special"
    assert body[0]["snippet"] is not None
    assert "[긴급] $100" in body[0]["snippet"]
    repo_mock.find_by_user_id.assert_awaited_once_with("user-1", 1, 10, "[긴급] $100")


async def test_get_sessions_owner_isolation_does_not_return_other_user_sessions() -> None:
    now = datetime.now(UTC)
    session_user2 = ConversationSession.restore(
        RestoreProps(
            session_id="session-user-2-welfare",
            user_id="user-2",
            title="다른 사용자 대화",
            turns=[
                TurnRecord(
                    role="assistant",
                    content="연차 유급휴가는 입사 1년 후 15일 부여됩니다.",
                    created_at=now,
                ),
            ],
            created_at=now,
            updated_at=now,
        )
    )

    all_sessions = [session_user2]

    repo_mock = MagicMock(spec=ConversationSessionRepository)

    async def mock_find_by_user_id(
        user_id: str, page: int = 1, limit: int = 10, keyword: str | None = None
    ) -> list[ConversationSession]:
        return [s for s in all_sessions if s.get_user_id() == user_id]

    repo_mock.find_by_user_id = AsyncMock(side_effect=mock_find_by_user_id)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions?userId=user-1&keyword=유급휴가")

    assert response.status_code == 200
    body = response.json()
    assert body == []
    repo_mock.find_by_user_id.assert_awaited_once_with("user-1", 1, 10, "유급휴가")


@pytest.mark.parametrize("empty_kw", ["", "   "])
async def test_get_sessions_with_empty_or_whitespace_keyword_returns_snippet_none(
    empty_kw: str,
) -> None:
    now = datetime.now(UTC)
    session = ConversationSession.restore(
        RestoreProps(
            session_id="session-empty-kw",
            user_id="user-1",
            title="일반 대화",
            turns=[
                TurnRecord(role="user", content="안녕하세요", created_at=now),
                TurnRecord(role="assistant", content="반갑습니다.", created_at=now),
            ],
            created_at=now,
            updated_at=now,
        )
    )
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_user_id = AsyncMock(return_value=[session])
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(f"/rag/sessions?userId=user-1&keyword={empty_kw}")

    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["snippet"] is None


@pytest.mark.parametrize("kw", ["매출 (Q3)", "[긴급] 배송", "$100"])
async def test_get_sessions_spec_special_character_keywords(kw: str) -> None:
    now = datetime.now(UTC)
    session = ConversationSession.restore(
        RestoreProps(
            session_id=f"session-spec-{kw}",
            user_id="user-1",
            title="특수문자 테스트",
            turns=[
                TurnRecord(
                    role="assistant",
                    content=f"결과 안내: 본문에 {kw} 내용이 포함되어 있습니다.",
                    created_at=now,
                ),
            ],
            created_at=now,
            updated_at=now,
        )
    )
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_user_id = AsyncMock(return_value=[session])
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions", params={"userId": "user-1", "keyword": kw})

    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["snippet"] is not None
    assert kw in body[0]["snippet"]
    repo_mock.find_by_user_id.assert_awaited_once_with("user-1", 1, 10, kw)


async def test_get_session_with_legacy_system_status_missing_returns_payload_intact() -> None:
    # SPEC-104 수용 기준 4 검증:
    # 과거 세션 데이터의 missing에 시스템 상태 문자열
    # ("관련 지식베이스 문서를 찾지 못함", "비평 파싱 실패")이 저장되어 있는 경우
    # 백엔드는 스키마 에러 없이 온전하게 페이로드를 클라이언트로 전달해야 한다.
    now = datetime.now(UTC)
    props = RestoreProps(
        session_id="session-legacy-missing-104",
        user_id="user-1",
        title="레거시 세션",
        turns=[
            TurnRecord(role="user", content="과거 질문", created_at=now),
            TurnRecord(
                role="assistant",
                content="과거 답변입니다.",
                created_at=now,
                confidence=0.0,
                missing=["관련 지식베이스 문서를 찾지 못함", "비평 파싱 실패"],
                iterations=1,
            ),
        ],
        created_at=now,
        updated_at=now,
    )
    session = ConversationSession.restore(props)

    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=session)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions/session-legacy-missing-104?userId=user-1")

    assert response.status_code == 200
    body = response.json()
    assert body["sessionId"] == "session-legacy-missing-104"
    assert len(body["turns"]) == 2
    assert body["turns"][1]["confidence"] == 0.0
    assert body["turns"][1]["missing"] == ["관련 지식베이스 문서를 찾지 못함", "비평 파싱 실패"]


async def test_get_session_detail_returns_is_bookmarked_field() -> None:
    now = datetime.now(UTC)

    # 1. 북마크된 세션
    props_bookmarked = RestoreProps(
        session_id="session-bm-true",
        user_id="user-1",
        title="북마크된 세션",
        turns=[TurnRecord(role="user", content="질문", created_at=now)],
        created_at=now,
        updated_at=now,
        is_bookmarked=True,
    )
    session_bm = ConversationSession.restore(props_bookmarked)

    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=session_bm)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.get("/rag/sessions/session-bm-true?userId=user-1")

    assert res.status_code == 200
    assert res.json()["isBookmarked"] is True

    # 2. 북마크되지 않은 세션
    props_unbookmarked = RestoreProps(
        session_id="session-bm-false",
        user_id="user-1",
        title="북마크 안 된 세션",
        turns=[TurnRecord(role="user", content="질문", created_at=now)],
        created_at=now,
        updated_at=now,
        is_bookmarked=False,
    )
    session_unbm = ConversationSession.restore(props_unbookmarked)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=session_unbm)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.get("/rag/sessions/session-bm-false?userId=user-1")

    assert res.status_code == 200
    assert res.json()["isBookmarked"] is False

    # 3. 레거시 세션 (isBookmarked 필드가 없던 문서)
    legacy_record = {
        "sessionId": "session-bm-legacy",
        "userId": "user-1",
        "title": "레거시 세션",
        "turns": [{"role": "user", "content": "질문", "createdAt": now}],
        "createdAt": now,
        "updatedAt": now,
    }
    session_legacy = ConversationSessionRepository._to_domain(legacy_record)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=session_legacy)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.get("/rag/sessions/session-bm-legacy?userId=user-1")

    assert res.status_code == 200
    assert res.json()["isBookmarked"] is False


async def test_get_session_returns_turns_with_is_budget_exhausted() -> None:
    now = datetime.now(UTC)
    props = RestoreProps(
        session_id="session-budget-exhausted-123",
        user_id="user-1",
        title="예산 소진 세션",
        turns=[
            TurnRecord(role="user", content="복잡한 에이전틱 질문", created_at=now),
            TurnRecord(
                role="assistant",
                content="비평이 생략된 답변입니다.",
                created_at=now,
                confidence=0.0,
                missing=[],
                iterations=1,
                is_budget_exhausted=True,
            ),
        ],
        created_at=now,
        updated_at=now,
    )
    session = ConversationSession.restore(props)

    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=session)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions/session-budget-exhausted-123?userId=user-1")

    assert response.status_code == 200
    body = response.json()
    assert body["sessionId"] == "session-budget-exhausted-123"
    assert len(body["turns"]) == 2
    assert body["turns"][0]["isBudgetExhausted"] is False
    assert body["turns"][1]["isBudgetExhausted"] is True
    assert body["turns"][1]["confidence"] == 0.0


async def test_get_session_returns_turns_with_rewritten_query() -> None:
    now = datetime.now(UTC)
    props = RestoreProps(
        session_id="session-rewritten-123",
        user_id="user-1",
        title="재작성 검색어 세션",
        turns=[
            TurnRecord(role="user", content="그 법률의 적용 대상은 누구인가요?", created_at=now),
            TurnRecord(
                role="assistant",
                content="산업안전보건법 적용 대상에 대한 답변입니다.",
                created_at=now,
                confidence=0.88,
                missing=[],
                rewritten_query="산업안전보건법 적용 대상",
            ),
        ],
        created_at=now,
        updated_at=now,
    )
    session = ConversationSession.restore(props)

    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=session)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions/session-rewritten-123?userId=user-1")

    assert response.status_code == 200
    body = response.json()
    assert body["sessionId"] == "session-rewritten-123"
    assert len(body["turns"]) == 2
    assert body["turns"][0]["rewrittenQuery"] is None
    assert body["turns"][1]["rewrittenQuery"] == "산업안전보건법 적용 대상"


async def test_get_session_returns_null_rewritten_query_for_legacy_or_unrewritten_turn() -> None:
    now = datetime.now(UTC)
    props = RestoreProps(
        session_id="session-legacy-123",
        user_id="user-1",
        title="레거시 세션",
        turns=[
            TurnRecord(role="user", content="일반 단발성 질문", created_at=now),
            TurnRecord(
                role="assistant",
                content="일반 답변입니다.",
                created_at=now,
                confidence=0.9,
                missing=[],
                rewritten_query=None,
            ),
        ],
        created_at=now,
        updated_at=now,
    )
    session = ConversationSession.restore(props)

    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=session)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions/session-legacy-123?userId=user-1")

    assert response.status_code == 200
    body = response.json()
    assert body["sessionId"] == "session-legacy-123"
    assert len(body["turns"]) == 2
    assert body["turns"][0]["rewrittenQuery"] is None
    assert body["turns"][1]["rewrittenQuery"] is None


async def test_rename_session_success() -> None:
    now = datetime.now(UTC)
    props = RestoreProps(
        session_id="sess-rename-1",
        user_id="user-1",
        title="원래 제목",
        turns=[
            TurnRecord(role="user", content="질문", created_at=now),
            TurnRecord(role="assistant", content="답변", created_at=now),
        ],
        created_at=now,
        updated_at=now,
    )
    session = ConversationSession.restore(props)

    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=session)
    repo_mock.update = AsyncMock(side_effect=lambda s: s)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.patch(
            "/rag/sessions/sess-rename-1/title?userId=user-1",
            json={"title": "2026 복리후생 규정"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["sessionId"] == "sess-rename-1"
    assert body["title"] == "2026 복리후생 규정"
    assert "updatedAt" in body
    assert body["isBookmarked"] is False
    repo_mock.find_by_id_for_user.assert_awaited_once_with("sess-rename-1", "user-1")
    repo_mock.update.assert_awaited_once()


async def test_rename_session_not_found() -> None:
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=None)
    repo_mock.update = AsyncMock()
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.patch(
            "/rag/sessions/other-session/title?userId=user-1",
            json={"title": "새 제목"},
        )

    assert response.status_code == 404
    body = response.json()
    assert body["detail"] == "대화 세션을 찾을 수 없습니다."
    repo_mock.update.assert_not_awaited()


async def test_rename_session_validation_error() -> None:
    session = ConversationSession.create("user-1", "원래 제목")
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_id_for_user = AsyncMock(return_value=session)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. 빈 문자열 (422)
        response_empty = await client.patch(
            "/rag/sessions/sess-1/title?userId=user-1",
            json={"title": ""},
        )
        assert response_empty.status_code == 422

        # 2. 100자 초과 (422)
        response_overflow = await client.patch(
            "/rag/sessions/sess-1/title?userId=user-1",
            json={"title": "가" * 101},
        )
        assert response_overflow.status_code == 422

        # 3. 공백만 있는 문자열 (400)
        response_whitespace = await client.patch(
            "/rag/sessions/sess-1/title?userId=user-1",
            json={"title": "    "},
        )
        assert response_whitespace.status_code == 400
        assert response_whitespace.json()["detail"] == "세션 제목은 비어 있을 수 없습니다."


async def test_get_sessions_passes_bookmarked_true_and_false() -> None:
    now = datetime.now(UTC)
    bookmarked_session = ConversationSession.restore(
        RestoreProps(
            session_id="session-bm-1",
            user_id="user-1",
            title="북마크 세션",
            turns=[TurnRecord(role="user", content="질문", created_at=now)],
            created_at=now,
            updated_at=now,
            is_bookmarked=True,
        )
    )
    unbookmarked_session = ConversationSession.restore(
        RestoreProps(
            session_id="session-unbm-1",
            user_id="user-1",
            title="일반 세션",
            turns=[TurnRecord(role="user", content="질문", created_at=now)],
            created_at=now,
            updated_at=now,
            is_bookmarked=False,
        )
    )

    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_user_id = AsyncMock(return_value=[bookmarked_session])
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res_true = await client.get("/rag/sessions?userId=user-1&bookmarked=true")

    assert res_true.status_code == 200
    body_true = res_true.json()
    assert len(body_true) == 1
    assert body_true[0]["sessionId"] == "session-bm-1"
    assert body_true[0]["isBookmarked"] is True
    repo_mock.find_by_user_id.assert_awaited_once_with(
        "user-1", 1, 10, None, bookmarked=True
    )

    repo_mock.find_by_user_id = AsyncMock(return_value=[unbookmarked_session])
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res_false = await client.get("/rag/sessions?userId=user-1&bookmarked=false")

    assert res_false.status_code == 200
    body_false = res_false.json()
    assert len(body_false) == 1
    assert body_false[0]["sessionId"] == "session-unbm-1"
    assert body_false[0]["isBookmarked"] is False
    repo_mock.find_by_user_id.assert_awaited_once_with(
        "user-1", 1, 10, None, bookmarked=False
    )


async def test_get_sessions_passes_bookmarked_with_keyword_and_q() -> None:
    now = datetime.now(UTC)
    session = ConversationSession.restore(
        RestoreProps(
            session_id="session-refund-bm",
            user_id="user-1",
            title="환불 정책 문의",
            turns=[TurnRecord(role="assistant", content="환불 규정 안내입니다.", created_at=now)],
            created_at=now,
            updated_at=now,
            is_bookmarked=True,
        )
    )
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_user_id = AsyncMock(return_value=[session])
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res_q = await client.get("/rag/sessions?userId=user-1&bookmarked=true&q=환불")

    assert res_q.status_code == 200
    assert res_q.json()[0]["sessionId"] == "session-refund-bm"
    repo_mock.find_by_user_id.assert_awaited_once_with(
        "user-1", 1, 10, "환불", bookmarked=True
    )

    repo_mock.find_by_user_id.reset_mock()
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res_kw = await client.get(
            "/rag/sessions?userId=user-1&bookmarked=false&keyword=환불"
        )

    assert res_kw.status_code == 200
    repo_mock.find_by_user_id.assert_awaited_once_with(
        "user-1", 1, 10, "환불", bookmarked=False
    )


@pytest.mark.parametrize(
    "query_string",
    [
        "bookmarked=invalid",
        "bookmarked=notabool",
        "page=0",
        "page=-1",
        "page=-2",
        "limit=0",
        "limit=-1",
        "limit=-5",
        "limit=101",
    ],
)
async def test_get_sessions_rejects_invalid_bookmarked_and_pagination_with_422(
    query_string: str,
) -> None:
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_user_id = AsyncMock(return_value=[])
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(f"/rag/sessions?userId=user-1&{query_string}")

    assert response.status_code == 422
    repo_mock.find_by_user_id.assert_not_awaited()


@pytest.mark.parametrize(("page", "limit"), [(1, 1), (1, 100)])
async def test_get_sessions_accepts_pagination_boundaries(page: int, limit: int) -> None:
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_user_id = AsyncMock(return_value=[])
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            f"/rag/sessions?userId=user-1&page={page}&limit={limit}"
        )

    assert response.status_code == 200
    assert response.json() == []
    repo_mock.find_by_user_id.assert_awaited_once_with("user-1", page, limit, None)













