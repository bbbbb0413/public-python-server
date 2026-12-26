"""SPEC-144 QA 수용 기준 검증 테스트.

대화 세션 목록의 `bookmarked` 필터 연동과 세션·북마크 목록 조회 페이징 검증이
HTTP 라우터 -> 서비스 -> 리포지토리 -> MongoDB 쿼리 전 구간에서
수용 기준 및 경계 케이스를 충족하는지 검증한다.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from bson import ObjectId
from httpx import ASGITransport, AsyncClient

from ai_service.feedback.dependencies import get_answer_feedback_repository
from ai_service.feedback.repository import AnswerFeedbackRepository
from ai_service.main import app
from ai_service.rag import router as rag_router
from ai_service.rag.dependencies import (
    get_bookmark_repository,
    get_conversation_session_repository,
)
from ai_service.rag.repository import BookmarkRepository, ConversationSessionRepository
from ai_service.rag.schemas import ConversationSession, RestoreProps, TurnRecord
from ai_service.rag.service import SessionService


class _InMemoryMongoCursor:
    """실제 MongoDB 커서의 sort/skip/limit 및 비동기 순회를 모사한다."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = list(docs)
        self.sort_args: tuple[Any, ...] | None = None
        self.skip_value: int | None = None
        self.limit_value: int | None = None

    def sort(self, field: str, direction: int) -> _InMemoryMongoCursor:
        self.sort_args = (field, direction)
        self._docs.sort(key=lambda d: d[field], reverse=(direction == -1))
        return self

    def skip(self, count: int) -> _InMemoryMongoCursor:
        if count < 0:
            raise AssertionError(f"MongoDB 커서에 음수 skip({count})이 전달됨")
        self.skip_value = count
        self._docs = self._docs[count:]
        return self

    def limit(self, count: int) -> _InMemoryMongoCursor:
        if count < 0:
            raise AssertionError(f"MongoDB 커서에 음수 limit({count})이 전달됨")
        self.limit_value = count
        if count > 0:
            self._docs = self._docs[:count]
        return self

    def __aiter__(self) -> _InMemoryMongoCursor:
        self._iter = iter(self._docs)
        return self

    async def __anext__(self) -> dict[str, Any]:
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration from None


def _matches_mongo_condition(doc: dict[str, Any], key: str, expected: Any) -> bool:
    if key == "$or":
        return any(
            all(_matches_mongo_condition(doc, k, v) for k, v in branch.items())
            for branch in expected
        )

    if isinstance(expected, dict):
        if "$ne" in expected:
            # MongoDB 규약: 필드가 누락된 문서는 {"$ne": True}에 매칭된다.
            return doc.get(key) != expected["$ne"]
        if "$regex" in expected:
            flags = re.IGNORECASE if "i" in expected.get("$options", "") else 0
            pattern = re.compile(expected["$regex"], flags)
            if key == "turns.content":
                return any(
                    isinstance(t.get("content"), str) and bool(pattern.search(t["content"]))
                    for t in doc.get("turns", [])
                )
            value = doc.get(key)
            return isinstance(value, str) and bool(pattern.search(value))
        raise AssertionError(f"지원하지 않는 연산자: {expected}")

    return doc.get(key) == expected


def _matches_mongo_query(doc: dict[str, Any], query: dict[str, Any]) -> bool:
    return all(_matches_mongo_condition(doc, key, value) for key, value in query.items())


class _InMemoryCollection:
    """MongoDB find 쿼리를 실제로 평가하고 마지막 쿼리·커서를 기록한다."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = list(docs)
        self.last_query: dict[str, Any] | None = None
        self.last_cursor: _InMemoryMongoCursor | None = None
        self.find_call_count = 0

    def find(self, query: dict[str, Any]) -> _InMemoryMongoCursor:
        self.find_call_count += 1
        self.last_query = query
        matched = [doc for doc in self._docs if _matches_mongo_query(doc, query)]
        self.last_cursor = _InMemoryMongoCursor(matched)
        return self.last_cursor


def _make_session_repo_with_docs(
    docs: list[dict[str, Any]],
) -> tuple[ConversationSessionRepository, _InMemoryCollection]:
    repo = ConversationSessionRepository.__new__(ConversationSessionRepository)
    collection = _InMemoryCollection(docs)
    repo._collection = collection  # type: ignore[assignment]
    return repo, collection


def _make_bookmark_repo_with_docs(
    docs: list[dict[str, Any]],
) -> tuple[BookmarkRepository, _InMemoryCollection]:
    repo = BookmarkRepository.__new__(BookmarkRepository)
    collection = _InMemoryCollection(docs)
    repo._collection = collection  # type: ignore[assignment]
    return repo, collection


@pytest.fixture(autouse=True)
def _cleanup_dependency_overrides():
    session_repo_mock = MagicMock(spec=ConversationSessionRepository)
    session_repo_mock.find_by_user_id = AsyncMock(return_value=[])
    app.dependency_overrides[get_conversation_session_repository] = lambda: session_repo_mock

    bookmark_repo_mock = MagicMock(spec=BookmarkRepository)
    bookmark_repo_mock.find_by_user_id = AsyncMock(return_value=[])
    app.dependency_overrides[get_bookmark_repository] = lambda: bookmark_repo_mock

    feedback_repo_mock = MagicMock(spec=AnswerFeedbackRepository)
    app.dependency_overrides[get_answer_feedback_repository] = lambda: feedback_repo_mock

    yield
    app.dependency_overrides.clear()


def _sample_session_docs() -> list[dict[str, Any]]:
    base_time = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    return [
        {
            "sessionId": "sess-user1-bm-refund-title",
            "userId": "user-1",
            "title": "환불 정책 문의",
            "turns": [
                {"role": "user", "content": "기간이 궁금합니다.", "createdAt": base_time},
                {"role": "assistant", "content": "7일 이내 가능합니다.", "createdAt": base_time},
            ],
            "createdAt": base_time,
            "updatedAt": base_time + timedelta(minutes=5),
            "isBookmarked": True,
        },
        {
            "sessionId": "sess-user1-bm-refund-turn",
            "userId": "user-1",
            "title": "주문 취소 안내",
            "turns": [
                {"role": "user", "content": "어떻게 처리하나요?", "createdAt": base_time},
                {
                    "role": "assistant",
                    "content": "결제 수단으로 자동 환불됩니다.",
                    "createdAt": base_time,
                },
            ],
            "createdAt": base_time,
            "updatedAt": base_time + timedelta(minutes=4),
            "isBookmarked": True,
        },
        {
            "sessionId": "sess-user1-bm-other-topic",
            "userId": "user-1",
            "title": "사내 복지 안내",
            "turns": [
                {"role": "assistant", "content": "연차는 15일입니다.", "createdAt": base_time},
            ],
            "createdAt": base_time,
            "updatedAt": base_time + timedelta(minutes=3),
            "isBookmarked": True,
        },
        {
            "sessionId": "sess-user1-unbm-explicit-refund",
            "userId": "user-1",
            "title": "미북마크 환불 질문",
            "turns": [
                {"role": "assistant", "content": "환불 절차 안내", "createdAt": base_time},
            ],
            "createdAt": base_time,
            "updatedAt": base_time + timedelta(minutes=2),
            "isBookmarked": False,
        },
        {
            # SPEC-080 이전 저장분: isBookmarked 필드가 아예 없는 레거시 문서
            "sessionId": "sess-user1-legacy-no-field",
            "userId": "user-1",
            "title": "레거시 환불 대화",
            "turns": [
                {"role": "user", "content": "레거시 질문", "createdAt": base_time},
            ],
            "createdAt": base_time,
            "updatedAt": base_time + timedelta(minutes=1),
        },
        {
            # 타인의 북마크+환불 세션 (소유자 격리 검증용)
            "sessionId": "sess-user2-bm-refund",
            "userId": "user-2",
            "title": "타인의 환불 정책",
            "turns": [
                {"role": "assistant", "content": "타인 환불 내역", "createdAt": base_time},
            ],
            "createdAt": base_time,
            "updatedAt": base_time + timedelta(minutes=6),
            "isBookmarked": True,
        },
        {
            # 타인의 레거시 문서 (소유자 격리 검증용)
            "sessionId": "sess-user2-legacy",
            "userId": "user-2",
            "title": "타인의 레거시 세션",
            "turns": [],
            "createdAt": base_time,
            "updatedAt": base_time,
        },
    ]


# ---------------------------------------------------------------------------
# 수용 기준 1: bookmarked=true + q=환불 수직 관통 및 소유자·북마크·키워드 AND 결합
# ---------------------------------------------------------------------------


async def test_ac1_bookmarked_true_and_q_combines_owner_bookmark_keyword_e2e() -> None:
    """수용 기준 1 검증:
    Given 사용자 user-1의 요청이
          GET /rag/sessions?userId=user-1&bookmarked=true&q=환불 로 들어올 때
    When get_sessions 라우터와 SessionService,
         ConversationSessionRepository.find_by_user_id가 실행되면
    Then HTTP 200을 반환하고 MongoDB 조회 쿼리에 userId, isBookmarked=True,
         $or(title/turns.content)가 모두 AND 결합되어 타인·미북마크 세션이 제외된다.
    """
    repo, collection = _make_session_repo_with_docs(_sample_session_docs())
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions?userId=user-1&bookmarked=true&q=환불")

    assert response.status_code == 200
    regex_cond = {"$regex": "환불", "$options": "i"}
    assert collection.last_query == {
        "userId": "user-1",
        "$or": [{"title": regex_cond}, {"turns.content": regex_cond}],
        "isBookmarked": True,
    }

    body = response.json()
    session_ids = [item["sessionId"] for item in body]
    assert session_ids == ["sess-user1-bm-refund-title", "sess-user1-bm-refund-turn"]
    assert all(item["isBookmarked"] is True for item in body)
    assert "환불" in (body[1]["snippet"] or "")


async def test_ac1_keyword_takes_precedence_over_q_and_escapes_special_chars_with_bookmarked() -> (
    None
):
    """수용 기준 1 보강 경계 케이스:
    keyword와 q가 함께 주어지면 keyword가 우선하며, 특수문자 키워드와 bookmarked=true가
    정규식 이스케이프 + AND 결합으로 안전하게 적용된다.
    """
    base_time = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    docs = [
        {
            "sessionId": "sess-special-match",
            "userId": "user-1",
            "title": "할인 안내",
            "turns": [
                {
                    "role": "assistant",
                    "content": "코드 [긴급] $100 적용 완료",
                    "createdAt": base_time,
                }
            ],
            "createdAt": base_time,
            "updatedAt": base_time,
            "isBookmarked": True,
        }
    ]
    repo, collection = _make_session_repo_with_docs(docs)
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/rag/sessions",
            params={
                "userId": "user-1",
                "keyword": "[긴급] $100",
                "q": "무시되는검색어",
                "bookmarked": "true",
            },
        )

    assert response.status_code == 200
    regex_cond = {"$regex": r"\[긴급\]\ \$100", "$options": "i"}
    assert collection.last_query == {
        "userId": "user-1",
        "$or": [{"title": regex_cond}, {"turns.content": regex_cond}],
        "isBookmarked": True,
    }
    assert [item["sessionId"] for item in response.json()] == ["sess-special-match"]


async def test_ac1_whitespace_keyword_with_bookmarked_true_omits_or_clause() -> None:
    """수용 기준 1 보강 경계 케이스:
    공백만 있는 검색어와 bookmarked=true가 함께 들어오면
    $or 없이 userId와 isBookmarked=True만 적용한다.
    """
    repo, collection = _make_session_repo_with_docs(_sample_session_docs())
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/rag/sessions",
            params={"userId": "user-1", "q": "   ", "bookmarked": "true"},
        )

    assert response.status_code == 200
    assert collection.last_query == {"userId": "user-1", "isBookmarked": True}
    assert len(response.json()) == 3


# ---------------------------------------------------------------------------
# 수용 기준 2: bookmarked=false 조회 시 레거시 문서(isBookmarked 누락) 포함 검증
# ---------------------------------------------------------------------------


async def test_ac2_bookmarked_false_includes_explicit_false_and_legacy_docs() -> None:
    """수용 기준 2 검증:
    Given GET /rag/sessions?userId=user-1&bookmarked=false 요청(레거시 문서 포함)
    When ConversationSessionRepository.find_by_user_id가 실행되면
    Then MongoDB 쿼리에 {"userId": "user-1", "isBookmarked": {"$ne": True}}가 설정되어
         isBookmarked=False 문서와 isBookmarked 필드 누락 레거시 문서 모두 포함되고
         북마크 문서와 타인의 문서는 제외된다.
    """
    repo, collection = _make_session_repo_with_docs(_sample_session_docs())
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions?userId=user-1&bookmarked=false")

    assert response.status_code == 200
    assert collection.last_query == {
        "userId": "user-1",
        "isBookmarked": {"$ne": True},
    }

    body = response.json()
    session_ids = [item["sessionId"] for item in body]
    assert session_ids == [
        "sess-user1-unbm-explicit-refund",
        "sess-user1-legacy-no-field",
    ]
    assert all(item["isBookmarked"] is False for item in body)


# ---------------------------------------------------------------------------
# 수용 기준 3: bookmarked 파라미터 생략 시 필터 미추가 및 4인자 하위 호환 검증
# ---------------------------------------------------------------------------


async def test_ac3_get_sessions_without_bookmarked_omits_filter_and_returns_all_user_sessions() -> (
    None
):
    """수용 기준 3 검증:
    Given GET /rag/sessions?userId=user-1 호출에 bookmarked 파라미터가 생략된 경우
    When get_sessions와 SessionService.get_sessions가 실행되면
    Then MongoDB 조회 쿼리에 isBookmarked 키가 없고 해당 사용자의 모든 세션이 반환된다.
    """
    repo, collection = _make_session_repo_with_docs(_sample_session_docs())
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions?userId=user-1")

    assert response.status_code == 200
    assert collection.last_query == {"userId": "user-1"}
    assert "isBookmarked" not in collection.last_query
    assert collection.last_cursor is not None
    assert collection.last_cursor.skip_value == 0
    assert collection.last_cursor.limit_value == 10

    session_ids = [item["sessionId"] for item in response.json()]
    assert session_ids == [
        "sess-user1-bm-refund-title",
        "sess-user1-bm-refund-turn",
        "sess-user1-bm-other-topic",
        "sess-user1-unbm-explicit-refund",
        "sess-user1-legacy-no-field",
    ]


async def test_ac3_session_service_preserves_4_arg_call_for_legacy_test_doubles() -> None:
    """수용 기준 3 하위 호환 검증:
    bookmarked 매개변수를 받지 않는 기존 4인자 테스트 더블에 대해서도
    bookmarked=None일 때 TypeError 없이 기존 4인자 계약을 유지한다.
    """
    now = datetime.now(UTC)
    sample = ConversationSession.restore(
        RestoreProps(
            session_id="sess-compat",
            user_id="user-1",
            title="호환 테스트",
            turns=[TurnRecord(role="user", content="안녕", created_at=now)],
            created_at=now,
            updated_at=now,
        )
    )

    class _LegacyFourArgRepo:
        def __init__(self) -> None:
            self.calls: list[tuple[str, int, int, str | None]] = []

        async def find_by_user_id(
            self, user_id: str, page: int, limit: int, keyword: str | None = None
        ) -> list[ConversationSession]:
            self.calls.append((user_id, page, limit, keyword))
            return [sample]

    legacy_repo = _LegacyFourArgRepo()
    service = SessionService(legacy_repo)

    result = await service.get_sessions("user-1", 1, 10, None)
    assert len(result) == 1
    assert legacy_repo.calls == [("user-1", 1, 10, None)]


# ---------------------------------------------------------------------------
# 수용 기준 4: 라우터 페이징·불리언 검증(422) 및 경계 정상값(200)
# ---------------------------------------------------------------------------


def test_ac4_router_pagination_constants_match_spec() -> None:
    """요구사항 상수 검증: MIN_PAGE=1, MIN_LIMIT=1, MAX_LIMIT=100."""
    assert rag_router.MIN_PAGE == 1
    assert rag_router.MIN_LIMIT == 1
    assert rag_router.MAX_LIMIT == 100


@pytest.mark.parametrize(
    "query_string",
    [
        "userId=user-1&page=0",
        "userId=user-1&page=-2",
        "userId=user-1&limit=0",
        "userId=user-1&limit=-5",
        "userId=user-1&limit=101",
        "userId=user-1&bookmarked=notabool",
        "userId=user-1&bookmarked=",
        "userId=user-1&page=abc",
        "userId=user-1&limit=1.5",
        "userId=user-1&bookmarked=true&page=0",
        "userId=user-1&bookmarked=true&limit=101",
        "page=1&limit=10",  # 필수 userId 누락
    ],
)
async def test_ac4_get_sessions_rejects_invalid_params_with_422_without_calling_repo(
    query_string: str,
) -> None:
    """수용 기준 4 검증(세션 목록):
    잘못된 페이징·불리언 값은 422를 반환하고 리포지토리를 호출하지 않는다.
    """
    repo_mock = MagicMock(spec=ConversationSessionRepository)
    repo_mock.find_by_user_id = AsyncMock(return_value=[])
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(f"/rag/sessions?{query_string}")

    assert response.status_code == 422
    repo_mock.find_by_user_id.assert_not_awaited()


@pytest.mark.parametrize(
    "query_string",
    [
        "userId=user-1&page=0",
        "userId=user-1&page=-2",
        "userId=user-1&limit=0",
        "userId=user-1&limit=-5",
        "userId=user-1&limit=101",
        "userId=user-1&page=abc",
        "userId=user-1&limit=1.5",
        "userId=user-1&q=환불&page=0",
        "userId=user-1&q=환불&limit=101",
        "page=1&limit=20",  # 필수 userId 누락
    ],
)
async def test_ac4_get_bookmarks_rejects_invalid_params_with_422_without_calling_repo(
    query_string: str,
) -> None:
    """수용 기준 4 검증(북마크 목록):
    잘못된 페이징 값은 422를 반환하고 리포지토리를 호출하지 않는다.
    """
    bookmark_repo_mock = MagicMock(spec=BookmarkRepository)
    bookmark_repo_mock.find_by_user_id = AsyncMock(return_value=[])
    app.dependency_overrides[get_bookmark_repository] = lambda: bookmark_repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(f"/rag/bookmarks?{query_string}")

    assert response.status_code == 422
    bookmark_repo_mock.find_by_user_id.assert_not_awaited()


@pytest.mark.parametrize(
    ("page", "limit", "bookmarked", "expected_skip"),
    [
        (1, 1, None, 0),
        (1, 100, None, 0),
        (1, 1, "true", 0),
        (1, 100, "false", 0),
        (3, 20, "true", 40),  # 프론트엔드 기본 limit=20 계약 및 페이지 오프셋 확인
    ],
)
async def test_ac4_get_sessions_boundary_values_return_200_and_apply_skip_limit(
    page: int, limit: int, bookmarked: str | None, expected_skip: int
) -> None:
    """수용 기준 4 검증(세션 경계 정상값): page=1, limit=1/100 등이 HTTP 200으로 정상 처리된다."""
    repo, collection = _make_session_repo_with_docs(_sample_session_docs())
    app.dependency_overrides[get_conversation_session_repository] = lambda: repo

    params: dict[str, Any] = {"userId": "user-1", "page": page, "limit": limit}
    if bookmarked is not None:
        params["bookmarked"] = bookmarked

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/rag/sessions", params=params)

    assert response.status_code == 200
    assert collection.last_cursor is not None
    assert collection.last_cursor.skip_value == expected_skip
    assert collection.last_cursor.limit_value == limit


@pytest.mark.parametrize(
    ("page", "limit", "expected_skip"),
    [
        (1, 1, 0),
        (1, 100, 0),
        (2, 20, 20),
    ],
)
async def test_ac4_get_bookmarks_boundary_values_return_200_and_apply_skip_limit(
    page: int, limit: int, expected_skip: int
) -> None:
    """수용 기준 4 검증(북마크 경계 정상값): page=1, limit=1/100 등이 HTTP 200으로 정상 처리된다."""
    now = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    bookmark_docs = [
        {
            "_id": ObjectId("507f1f77bcf86cd799439011"),
            "userId": "user-1",
            "sessionId": "sess-1",
            "turnIndex": 1,
            "title": "환불 정책",
            "content": "환불 안내",
            "note": "중요",
            "createdAt": now,
        }
    ]
    repo, collection = _make_bookmark_repo_with_docs(bookmark_docs)
    app.dependency_overrides[get_bookmark_repository] = lambda: repo

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/rag/bookmarks",
            params={"userId": "user-1", "page": page, "limit": limit},
        )

    assert response.status_code == 200
    assert collection.last_cursor is not None
    assert collection.last_cursor.skip_value == expected_skip
    assert collection.last_cursor.limit_value == limit


# ---------------------------------------------------------------------------
# 수용 기준 5: 리포지토리 직접 호출 시 page < 1 또는 limit < 1 즉시 ValueError 방어
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("page", "limit", "expected_keyword"),
    [
        (0, 10, "page"),
        (-1, 10, "page"),
        (-100, 10, "page"),
        (1, 0, "limit"),
        (1, -1, "limit"),
        (1, -5, "limit"),
        (0, 0, "page"),
        (-2, -5, "page"),
    ],
)
async def test_ac5_session_repository_direct_call_raises_value_error_before_mongo_cursor(
    page: int, limit: int, expected_keyword: str
) -> None:
    """수용 기준 5 검증(세션 리포지토리):
    page <= 0 또는 limit <= 0으로 직접 호출 시
    MongoDB 커서를 호출하기 전에 즉시 ValueError를 발생시킨다.
    """
    repo, collection = _make_session_repo_with_docs(_sample_session_docs())

    with pytest.raises(ValueError, match=expected_keyword):
        await repo.find_by_user_id(
            "user-1", page=page, limit=limit, keyword="환불", bookmarked=True
        )

    assert collection.find_call_count == 0


@pytest.mark.parametrize(
    ("page", "limit", "expected_keyword"),
    [
        (0, 20, "page"),
        (-1, 20, "page"),
        (-100, 20, "page"),
        (1, 0, "limit"),
        (1, -1, "limit"),
        (1, -5, "limit"),
        (0, 0, "page"),
        (-2, -5, "page"),
    ],
)
async def test_ac5_bookmark_repository_direct_call_raises_value_error_before_mongo_cursor(
    page: int, limit: int, expected_keyword: str
) -> None:
    """수용 기준 5 검증(북마크 리포지토리):
    page <= 0 또는 limit <= 0으로 직접 호출 시
    MongoDB 커서를 호출하기 전에 즉시 ValueError를 발생시킨다.
    """
    repo, collection = _make_bookmark_repo_with_docs([])

    with pytest.raises(ValueError, match=expected_keyword):
        await repo.find_by_user_id("user-1", page=page, limit=limit, query="환불")

    assert collection.find_call_count == 0
