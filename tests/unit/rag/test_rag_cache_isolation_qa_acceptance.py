from collections.abc import AsyncIterator
from contextlib import ExitStack
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from ai_service.core.config import Settings
from ai_service.knowledge.application.ingest_document_use_case import IngestDocumentUseCase
from ai_service.knowledge.dependencies import get_document_repository, get_vector_store
from ai_service.knowledge.repository import DocumentRepository, QdrantVectorAdapter
from ai_service.knowledge.schemas import (
    Document,
    IngestDocumentCommand,
    SimilaritySearchResult,
    VectorDocumentMetadata,
)
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.schemas import GatewayCallCommand
from ai_service.main import app, lifespan
from ai_service.prompt.schemas import PromptTemplate
from ai_service.prompt.service import PromptService
from ai_service.rag.application.ask_command import AskCommand
from ai_service.rag.application.ask_use_case import AskUseCase
from ai_service.rag.application.conversational_query_rewriter_service import (
    ConversationalQueryRewriter,
)
from ai_service.rag.application.filter.rag_content_validator import (
    GuardrailVerdict,
    RagContentValidator,
)
from ai_service.rag.application.filter.secret_pii_scanner import SecretPiiScanner
from ai_service.rag.application.hybrid_search_use_case import (
    HybridSearchResult,
    HybridSearchUseCase,
)
from ai_service.rag.infrastructure.cache.redis_llm_cache_adapter import (
    INVALIDATE_BATCH_SIZE,
    LLM_CACHE_KEY_PREFIX,
    RedisLlmCacheAdapter,
)
from ai_service.rag.repository import ConversationSessionRepository
from ai_service.rag.schemas import ConversationSession


def _make_settings() -> Settings:
    return Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=False,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )


def _make_chunk(
    document_id: str = "doc-refund-1",
    chunk_index: int = 0,
    text: str = "환불은 구매일로부터 7일 이내에 가능합니다.",
    parent_text: str | None = None,
) -> SimilaritySearchResult:
    return SimilaritySearchResult(
        text=text,
        score=0.92,
        metadata=VectorDocumentMetadata(
            document_id=document_id,
            file_name="refund_policy.pdf",
            chunk_index=chunk_index,
            parent_text=parent_text,
        ),
    )


def _make_in_memory_cache() -> tuple[AsyncMock, dict[str, str], list[str]]:
    store: dict[str, str] = {}
    queried_keys: list[str] = []
    cache = AsyncMock()

    async def _get(key: str) -> str | None:
        queried_keys.append(key)
        return store.get(key)

    async def _set(key: str, value: str, _ttl: int) -> None:
        store[key] = value

    cache.get.side_effect = _get
    cache.set_with_ttl.side_effect = _set
    return cache, store, queried_keys


def _make_recording_gateway(
    answers: list[str],
) -> tuple[MagicMock, list[GatewayCallCommand]]:
    recorded: list[GatewayCallCommand] = []
    answer_iter = iter(answers)
    gateway = MagicMock(spec=LlmGatewayService)

    def _stream(command: GatewayCallCommand) -> AsyncIterator[str]:
        recorded.append(command)
        text = next(answer_iter)

        async def _gen() -> AsyncIterator[str]:
            yield text

        return _gen()

    gateway.stream.side_effect = _stream
    return gateway, recorded


def _make_ingest_deps() -> dict[str, MagicMock | AsyncMock]:
    doc_repo = AsyncMock()
    doc_repo.save_original_file = AsyncMock()
    doc_repo.persist = AsyncMock(
        side_effect=lambda doc: Document(
            id="doc-qa-1",
            file_name=doc.file_name,
            mime_type=doc.mime_type,
            chunk_count=doc.chunk_count,
            status=doc.status,
            created_at=doc.created_at,
        )
    )
    doc_repo.update = AsyncMock(side_effect=lambda doc: doc)
    doc_repo.find_by_id = AsyncMock(return_value=None)

    vector_store = AsyncMock()
    vector_store.upsert = AsyncMock()
    vector_store.find_point_ids_by_document_id = AsyncMock(return_value=[])
    vector_store.delete_points_by_ids = AsyncMock()

    embedding_provider = AsyncMock()
    embedding_provider.embed = AsyncMock(side_effect=lambda texts: [[0.1] * 1536 for _ in texts])

    llm_provider = AsyncMock()
    rag_validator = MagicMock(spec=RagContentValidator)
    rag_validator.inspect_input.return_value = GuardrailVerdict.allow()

    return {
        "doc_repo": doc_repo,
        "vector_store": vector_store,
        "embedding_provider": embedding_provider,
        "llm_provider": llm_provider,
        "rag_validator": rag_validator,
    }


def _async_iter(items: list[str]) -> AsyncIterator[str]:
    async def _gen() -> AsyncIterator[str]:
        for item in items:
            yield item

    return _gen()


@pytest.mark.asyncio
async def test_ac1_user_a_personal_prompt_cache_not_leaked_to_user_b() -> None:
    """수용 기준 1 검증:

    Given 동일한 지식베이스 문서 청크와 동일한 질문("환불 정책 알려줘")이 주어졌을 때
    When 사용자 A(개인 프롬프트 활성화)가 질문한 뒤
         사용자 B(기본 전역 프롬프트)가 같은 질문을 실행하면
    Then 두 요청은 서로 다른 캐시 키를 생성하여
         사용자 A의 캐시 응답이 사용자 B에게 반환되지 않는다.
    """
    chunk = _make_chunk()
    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[chunk], query_embedding=[0.1, 0.2]
    )

    prompt_a = PromptTemplate.create(
        "rag-qa-system",
        "Answer in English in 3 lines.\n{{context}}\n{{currentDate}}",
        ["context", "currentDate"],
        version=1,
        user_id="user-a",
    )
    prompt_global = PromptTemplate.create(
        "rag-qa-system",
        "한국어 기본 전역 프롬프트입니다.\n{{context}}\n{{currentDate}}",
        ["context", "currentDate"],
        version=1,
        user_id=None,
    )
    prompt_service = AsyncMock(spec=PromptService)
    prompt_service.execute.side_effect = (
        lambda _name, uid=None: prompt_a if uid == "user-a" else prompt_global
    )

    gateway, recorded = _make_recording_gateway(
        ["Refund is allowed within 7 days.", "구매일로부터 7일 이내 환불 가능합니다."]
    )
    llm_cache, cache_store, queried_keys = _make_in_memory_cache()
    semantic_cache = AsyncMock()
    session_repo = AsyncMock(spec=ConversationSessionRepository)
    query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    query_rewriter.is_follow_up.return_value = False

    use_case = AskUseCase(
        llm_gateway=gateway,
        hybrid_search=hybrid_search,
        get_active_prompt=prompt_service,
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        settings=_make_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo,
        query_rewriter=query_rewriter,
    )

    res_a = [
        item
        async for item in use_case.execute(
            AskCommand(question="환불 정책 알려줘", user_id="user-a")
        )
    ]
    res_b = [
        item
        async for item in use_case.execute(
            AskCommand(question="환불 정책 알려줘", user_id="user-b")
        )
    ]

    assert len(queried_keys) == 2
    assert queried_keys[0] != queried_keys[1]
    assert queried_keys[0].startswith(LLM_CACHE_KEY_PREFIX)
    assert queried_keys[1].startswith(LLM_CACHE_KEY_PREFIX)
    assert "Refund is allowed within 7 days." in res_a
    assert "Refund is allowed within 7 days." not in res_b
    assert "구매일로부터 7일 이내 환불 가능합니다." in res_b
    assert len(recorded) == 2
    assert "Answer in English in 3 lines." in recorded[0].messages[0].content
    assert "한국어 기본 전역 프롬프트입니다." in recorded[1].messages[0].content
    assert len(cache_store) == 2


@pytest.mark.asyncio
async def test_ac2_prompt_version_switch_and_content_change_cause_cache_miss() -> None:
    """수용 기준 2 검증:

    Given 동일 사용자가 개인 프롬프트 v1을 활성화한 상태에서 질문해 응답이 캐시되었을 때
    When 해당 사용자가 개인 프롬프트 v2로 전환하거나 프롬프트 본문을 변경한 뒤
         같은 질문을 다시 실행하면
    Then 프롬프트 지문이 달라져 캐시 미스가 발생하고 새 프롬프트 기준으로 LLM 응답을 생성한다.
    """
    chunk = _make_chunk()
    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[chunk], query_embedding=[0.1, 0.2]
    )

    prompt_v1 = PromptTemplate.create(
        "rag-qa-system",
        "[V1] 간결하게 답하세요.\n{{context}}\n{{currentDate}}",
        ["context", "currentDate"],
        version=1,
        user_id="user-a",
    )
    prompt_v2 = PromptTemplate.create(
        "rag-qa-system",
        "[V2] 표로 정리해서 답하세요.\n{{context}}\n{{currentDate}}",
        ["context", "currentDate"],
        version=2,
        user_id="user-a",
    )
    prompt_v2_edited = PromptTemplate.create(
        "rag-qa-system",
        "[V2-EDITED] 단계별 목록으로 답하세요.\n{{context}}\n{{currentDate}}",
        ["context", "currentDate"],
        version=2,
        user_id="user-a",
    )

    current_prompt = prompt_v1
    prompt_service = AsyncMock(spec=PromptService)
    prompt_service.execute.side_effect = lambda _name, _uid=None: current_prompt

    gateway, recorded = _make_recording_gateway(["V1 응답", "V2 응답", "V2 수정 응답"])
    llm_cache, _store, queried_keys = _make_in_memory_cache()
    semantic_cache = AsyncMock()
    session_repo = AsyncMock(spec=ConversationSessionRepository)
    query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    query_rewriter.is_follow_up.return_value = False

    use_case = AskUseCase(
        llm_gateway=gateway,
        hybrid_search=hybrid_search,
        get_active_prompt=prompt_service,
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        settings=_make_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo,
        query_rewriter=query_rewriter,
    )

    # 1. v1 질의 -> 캐시 저장 (프롬프트는 1회만 조회)
    res_v1 = [
        item
        async for item in use_case.execute(
            AskCommand(question="환불 정책 알려줘", user_id="user-a")
        )
    ]
    assert "V1 응답" in res_v1
    assert prompt_service.execute.await_count == 1

    # 2. v1 동일 재질의 -> 캐시 적중
    res_v1_hit = [
        item
        async for item in use_case.execute(
            AskCommand(question="환불 정책 알려줘", user_id="user-a")
        )
    ]
    assert "V1 응답" in res_v1_hit
    assert len(recorded) == 1
    assert prompt_service.execute.await_count == 2

    # 3. v2 전환 -> 캐시 미스, 새 프롬프트로 LLM 호출 (요청당 프롬프트 1회 조회)
    current_prompt = prompt_v2
    res_v2 = [
        item
        async for item in use_case.execute(
            AskCommand(question="환불 정책 알려줘", user_id="user-a")
        )
    ]
    assert "V2 응답" in res_v2
    assert len(recorded) == 2
    assert "[V2] 표로 정리해서 답하세요." in recorded[1].messages[0].content
    assert prompt_service.execute.await_count == 3

    # 4. 동일 버전(v2)에서 본문 변경 -> 캐시 미스, 변경된 본문으로 LLM 호출
    current_prompt = prompt_v2_edited
    res_v2_edited = [
        item
        async for item in use_case.execute(
            AskCommand(question="환불 정책 알려줘", user_id="user-a")
        )
    ]
    assert "V2 수정 응답" in res_v2_edited
    assert len(recorded) == 3
    assert "[V2-EDITED] 단계별 목록으로 답하세요." in recorded[2].messages[0].content
    assert prompt_service.execute.await_count == 4

    # v1, v2, v2-edited 캐시 키는 모두 서로 달라야 함
    assert queried_keys[0] == queried_keys[1]
    assert len({queried_keys[0], queried_keys[2], queried_keys[3]}) == 3


@pytest.mark.asyncio
async def test_ac3_multi_turn_history_and_rewritten_query_isolate_cache_keys() -> None:
    """수용 기준 3 검증:

    Given 다중 턴 대화에서 서로 다른 이전 대화 이력 또는
          서로 다른 재작성 검색어(search_question)를 가진 두 요청이
          동일한 후속 질문("자세히 알려줘")과 동일 문서 ID를 참조할 때
    When AskUseCase.execute가 캐시 키를 계산하면
    Then 두 요청의 캐시 키가 서로 다르게 생성되어 이전 대화 맥락의 캐시 응답이 오염 반환되지 않는다.
    """
    chunk = _make_chunk(document_id="doc-shared", chunk_index=0, text="공통 약관 문서")
    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[chunk], query_embedding=[0.1, 0.2]
    )
    prompt_service = AsyncMock(spec=PromptService)
    prompt_service.execute.return_value = PromptTemplate.create(
        "rag-qa-system", "{{context}} {{currentDate}}", ["context", "currentDate"]
    )

    # 케이스 A: 재작성 검색어만 다른 경우 (동일 대화 이력, 동일 후속 질문)
    rewriter_diff_rewrite = AsyncMock(spec=ConversationalQueryRewriter)
    rewriter_diff_rewrite.is_follow_up.return_value = True
    rewriter_diff_rewrite.rewrite.side_effect = [
        "유료 플랜 환불 조건 상세",
        "기업 플랜 환불 조건 상세",
    ]
    gateway_a, _ = _make_recording_gateway(["유료 플랜 답변", "기업 플랜 답변"])
    cache_a, _, keys_a = _make_in_memory_cache()
    session_repo_a = AsyncMock(spec=ConversationSessionRepository)

    use_case_a = AskUseCase(
        llm_gateway=gateway_a,
        hybrid_search=hybrid_search,
        get_active_prompt=prompt_service,
        llm_cache=cache_a,
        semantic_cache=AsyncMock(),
        settings=_make_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo_a,
        query_rewriter=rewriter_diff_rewrite,
    )

    shared_history = [{"role": "user", "content": "플랜 환불 규정 알려줘"}]
    res_a1 = [
        item
        async for item in use_case_a.execute(
            AskCommand(
                question="자세히 알려줘",
                user_id="user-a",
                conversation_history=shared_history,
            )
        )
    ]
    res_a2 = [
        item
        async for item in use_case_a.execute(
            AskCommand(
                question="자세히 알려줘",
                user_id="user-a",
                conversation_history=shared_history,
            )
        )
    ]
    assert keys_a[0] != keys_a[1]
    assert "유료 플랜 답변" in res_a1
    assert "기업 플랜 답변" in res_a2
    assert "유료 플랜 답변" not in res_a2

    # 케이스 B: 세션에서 복원된 이전 대화 이력만 다른 경우 (재작성 없음, 동일 후속 질문)
    session_1 = ConversationSession.create("user-a", "세션1").append_turn(
        "환불 정책 알려줘", "7일 이내 환불 가능합니다."
    )
    session_2 = ConversationSession.create("user-a", "세션2").append_turn(
        "배송 정책 알려줘", "기본 배송비는 3,000원입니다."
    )
    session_repo_b = AsyncMock(spec=ConversationSessionRepository)
    session_repo_b.find_by_id.side_effect = lambda sid: (
        session_1 if sid == "sess-1" else session_2
    )

    rewriter_no_rewrite = AsyncMock(spec=ConversationalQueryRewriter)
    rewriter_no_rewrite.is_follow_up.return_value = False
    gateway_b, _ = _make_recording_gateway(["세션1 환불 답변", "세션2 배송 답변"])
    cache_b, _, keys_b = _make_in_memory_cache()

    use_case_b = AskUseCase(
        llm_gateway=gateway_b,
        hybrid_search=hybrid_search,
        get_active_prompt=prompt_service,
        llm_cache=cache_b,
        semantic_cache=AsyncMock(),
        settings=_make_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=session_repo_b,
        query_rewriter=rewriter_no_rewrite,
    )

    res_b1 = [
        item
        async for item in use_case_b.execute(
            AskCommand(question="자세히 알려줘", user_id="user-a", session_id="sess-1")
        )
    ]
    res_b2 = [
        item
        async for item in use_case_b.execute(
            AskCommand(question="자세히 알려줘", user_id="user-a", session_id="sess-2")
        )
    ]
    assert keys_b[0] != keys_b[1]
    assert "세션1 환불 답변" in res_b1
    assert "세션2 배송 답변" in res_b2
    assert "세션1 환불 답변" not in res_b2


@pytest.mark.asyncio
async def test_ac4_reindexed_chunk_text_or_parent_text_change_misses_cache() -> None:
    """수용 기준 4 검증:

    Given 동일 document_id와 동일 chunk_index를 가진 문서가 재색인되어
          청크 본문(text 또는 parent_text)이 갱신되었을 때
    When 동일한 질문을 다시 실행하면
    Then 청크 본문 해시 변경으로 구버전 캐시 키와 다른 키가 생성되어
         최신 문서 내용 기반의 응답을 생성한다.
    """
    chunk_v1 = _make_chunk(
        document_id="doc-policy-1",
        chunk_index=0,
        text="요약 청크",
        parent_text="구버전 부모 본문: 환불 기한 7일",
    )
    chunk_v2_parent = _make_chunk(
        document_id="doc-policy-1",
        chunk_index=0,
        text="요약 청크",
        parent_text="신버전 부모 본문: 환불 기한 14일",
    )
    chunk_v3_text_only = _make_chunk(
        document_id="doc-policy-1",
        chunk_index=0,
        text="신버전 직본문: 환불 기한 30일",
        parent_text=None,
    )

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=[chunk_v1], query_embedding=[0.1, 0.2]),
        HybridSearchResult(chunks=[chunk_v2_parent], query_embedding=[0.1, 0.2]),
        HybridSearchResult(chunks=[chunk_v3_text_only], query_embedding=[0.1, 0.2]),
    ]
    prompt_service = AsyncMock(spec=PromptService)
    prompt_service.execute.return_value = PromptTemplate.create(
        "rag-qa-system", "{{context}} {{currentDate}}", ["context", "currentDate"]
    )
    gateway, recorded = _make_recording_gateway(["7일 안내", "14일 안내", "30일 안내"])
    llm_cache, _, queried_keys = _make_in_memory_cache()
    query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    query_rewriter.is_follow_up.return_value = False

    use_case = AskUseCase(
        llm_gateway=gateway,
        hybrid_search=hybrid_search,
        get_active_prompt=prompt_service,
        llm_cache=llm_cache,
        semantic_cache=AsyncMock(),
        settings=_make_settings(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=AsyncMock(spec=ConversationSessionRepository),
        query_rewriter=query_rewriter,
    )

    res_1 = [
        item
        async for item in use_case.execute(AskCommand(question="환불 기한은?", user_id="user-a"))
    ]
    res_2 = [
        item
        async for item in use_case.execute(AskCommand(question="환불 기한은?", user_id="user-a"))
    ]
    res_3 = [
        item
        async for item in use_case.execute(AskCommand(question="환불 기한은?", user_id="user-a"))
    ]

    assert len(set(queried_keys)) == 3
    assert "7일 안내" in res_1
    assert "14일 안내" in res_2
    assert "30일 안내" in res_3
    assert "구버전 부모 본문: 환불 기한 7일" in recorded[0].messages[0].content
    assert "신버전 부모 본문: 환불 기한 14일" in recorded[1].messages[0].content
    assert "신버전 직본문: 환불 기한 30일" in recorded[2].messages[0].content


@pytest.mark.asyncio
async def test_ac5_ingest_and_reindex_invalidate_cache_only_after_processed_update() -> None:
    """수용 기준 5 검증:

    Given IngestDocumentUseCase.execute에 llm_cache가 주입되어 있고
          문서 인제스트(또는 재색인)가 정상 완료될 때
    When 문서 상태가 processed로 저장되면
    Then llm_cache.invalidate_all()이 1회 호출된다.
         반대로 인제스트 도중 예외가 발생해 실패한 경우(경계 케이스)에는 호출되지 않는다.
    """
    # 1. 재색인 성공 시: document_repo.update(processed) 이후 invalidate_all() 1회 호출
    deps = _make_ingest_deps()
    existing_doc = Document(
        id="doc-reindex-1",
        file_name="policy.txt",
        mime_type="text/plain",
        chunk_count=2,
        status="processed",
        created_at=datetime.now(UTC),
    )
    deps["doc_repo"].find_by_id = AsyncMock(return_value=existing_doc)

    call_order: list[str] = []

    async def _record_update(doc: Document) -> Document:
        call_order.append(f"update:{doc.status}")
        return doc

    async def _record_invalidate() -> int:
        call_order.append("invalidate_all")
        return 5

    deps["doc_repo"].update = AsyncMock(side_effect=_record_update)
    llm_cache = AsyncMock()
    llm_cache.invalidate_all.side_effect = _record_invalidate

    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=deps["llm_provider"],
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=False,
        llm_cache=llm_cache,
    )

    result = await use_case.execute(
        IngestDocumentCommand(
            document_id="doc-reindex-1",
            file_name="policy.txt",
            mime_type="text/plain",
            content=b"Updated refund policy text.",
        )
    )

    assert result.status == "processed"
    llm_cache.invalidate_all.assert_awaited_once()
    assert call_order == ["update:processed", "invalidate_all"]

    # 2. 경계 케이스: 가드레일 차단으로 재색인 실패 시 캐시 무효화 미호출
    deps_blocked = _make_ingest_deps()
    deps_blocked["doc_repo"].find_by_id = AsyncMock(return_value=existing_doc)
    deps_blocked["rag_validator"].inspect_input.return_value = GuardrailVerdict.block(
        "인젝션 감지"
    )
    llm_cache_blocked = AsyncMock()
    use_case_blocked = IngestDocumentUseCase(
        document_repo=deps_blocked["doc_repo"],
        vector_store=deps_blocked["vector_store"],
        embedding_provider=deps_blocked["embedding_provider"],
        llm_provider=deps_blocked["llm_provider"],
        rag_validator=deps_blocked["rag_validator"],
        contextual_embeddings_enabled=False,
        llm_cache=llm_cache_blocked,
    )

    with pytest.raises(ValueError, match="인제스트 차단: 인젝션 감지"):
        await use_case_blocked.execute(
            IngestDocumentCommand(
                document_id="doc-reindex-1",
                file_name="policy.txt",
                mime_type="text/plain",
                content=b"malicious prompt",
            )
        )
    llm_cache_blocked.invalidate_all.assert_not_called()

    # 3. 경계 케이스: document_repo.update(processed) 실패 시 캐시 무효화 미호출
    deps_db_err = _make_ingest_deps()
    update_attempts = 0

    async def _fail_first_update(doc: Document) -> Document:
        nonlocal update_attempts
        update_attempts += 1
        if update_attempts == 1:
            raise RuntimeError("MongoDB write error")
        return doc

    deps_db_err["doc_repo"].update = AsyncMock(side_effect=_fail_first_update)
    llm_cache_db_err = AsyncMock()
    use_case_db_err = IngestDocumentUseCase(
        document_repo=deps_db_err["doc_repo"],
        vector_store=deps_db_err["vector_store"],
        embedding_provider=deps_db_err["embedding_provider"],
        llm_provider=deps_db_err["llm_provider"],
        rag_validator=deps_db_err["rag_validator"],
        contextual_embeddings_enabled=False,
        llm_cache=llm_cache_db_err,
    )

    with pytest.raises(RuntimeError, match="MongoDB write error"):
        await use_case_db_err.execute(
            IngestDocumentCommand(
                file_name="db_err.txt",
                mime_type="text/plain",
                content=b"valid document text",
            )
        )
    llm_cache_db_err.invalidate_all.assert_not_called()


@pytest.mark.asyncio
async def test_ac6_delete_document_invalidates_cache_after_deletions_via_app_state() -> None:
    """수용 기준 6 검증:

    Given DELETE /knowledge/documents/{document_id} 요청이 정상 처리될 때
    When Qdrant 벡터와 MongoDB 문서 삭제가 완료되면
    Then app.state.llm_cache의 invalidate_all()이 1회 호출되어 낡은 응답 캐시가 정리된다.
    """
    call_order: list[str] = []

    repo_mock = MagicMock(spec=DocumentRepository)
    repo_mock.remove = AsyncMock(side_effect=lambda doc_id: call_order.append(f"repo:{doc_id}"))
    vector_store_mock = MagicMock(spec=QdrantVectorAdapter)
    vector_store_mock.delete_by_document_id = AsyncMock(
        side_effect=lambda doc_id: call_order.append(f"vector:{doc_id}")
    )
    llm_cache_mock = AsyncMock()
    llm_cache_mock.invalidate_all = AsyncMock(
        side_effect=lambda: (call_order.append("invalidate_all"), 3)[1]
    )

    previous_llm_cache = getattr(app.state, "llm_cache", None)
    had_llm_cache = hasattr(app.state, "llm_cache")
    app.state.llm_cache = llm_cache_mock
    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_vector_store] = lambda: vector_store_mock

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.delete("/knowledge/documents/doc-ac6-1")
    finally:
        app.dependency_overrides.clear()
        if had_llm_cache:
            app.state.llm_cache = previous_llm_cache
        elif hasattr(app.state, "llm_cache"):
            delattr(app.state, "llm_cache")

    assert response.status_code == 204
    assert call_order == ["vector:doc-ac6-1", "repo:doc-ac6-1", "invalidate_all"]
    llm_cache_mock.invalidate_all.assert_awaited_once()


@pytest.mark.asyncio
async def test_ac6_delete_document_skips_invalidation_when_repo_delete_fails() -> None:
    """수용 기준 6 경계 케이스: 문서 삭제 실패 시 캐시 무효화가 실행되지 않는다."""
    repo_mock = MagicMock(spec=DocumentRepository)
    repo_mock.remove = AsyncMock(side_effect=RuntimeError("MongoDB delete failed"))
    vector_store_mock = MagicMock(spec=QdrantVectorAdapter)
    vector_store_mock.delete_by_document_id = AsyncMock()
    llm_cache_mock = AsyncMock()

    previous_llm_cache = getattr(app.state, "llm_cache", None)
    had_llm_cache = hasattr(app.state, "llm_cache")
    app.state.llm_cache = llm_cache_mock
    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_vector_store] = lambda: vector_store_mock

    try:
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.delete("/knowledge/documents/doc-ac6-fail")
    finally:
        app.dependency_overrides.clear()
        if had_llm_cache:
            app.state.llm_cache = previous_llm_cache
        elif hasattr(app.state, "llm_cache"):
            delattr(app.state, "llm_cache")

    assert response.status_code == 500
    llm_cache_mock.invalidate_all.assert_not_called()


@pytest.mark.asyncio
async def test_ac7_invalidate_all_empty_and_exact_batch_boundary_without_keys_cmd() -> None:
    """수용 기준 7 검증:

    Given RedisLlmCacheAdapter.invalidate_all() 실행 시 Redis에 llm:cache: 접두사 키가 0건인 경우
    When invalidate_all()을 호출하면
    Then redis.delete 및 redis.keys를 호출하지 않고 안전하게 0을 반환한다.
         또한 정확히 배치 크기(INVALIDATE_BATCH_SIZE) 건일 때 delete를 정확히 1회 호출한다.
    """
    # 1. 0건 경계 케이스
    empty_redis = AsyncMock()
    empty_redis.scan_iter = lambda match: _async_iter([])
    adapter_empty = RedisLlmCacheAdapter(empty_redis)

    deleted_empty = await adapter_empty.invalidate_all()

    assert deleted_empty == 0
    empty_redis.delete.assert_not_called()
    empty_redis.keys.assert_not_called()

    # 2. 정확히 INVALIDATE_BATCH_SIZE건 경계 케이스
    exact_keys = [f"{LLM_CACHE_KEY_PREFIX}{i}" for i in range(INVALIDATE_BATCH_SIZE)]
    exact_redis = AsyncMock()
    exact_redis.scan_iter = lambda match: _async_iter(exact_keys)
    exact_redis.delete.side_effect = lambda *batch: len(batch)
    adapter_exact = RedisLlmCacheAdapter(exact_redis)

    deleted_exact = await adapter_exact.invalidate_all()

    assert deleted_exact == INVALIDATE_BATCH_SIZE
    assert exact_redis.delete.await_count == 1
    assert len(exact_redis.delete.await_args.args) == INVALIDATE_BATCH_SIZE
    exact_redis.keys.assert_not_called()


@pytest.mark.asyncio
async def test_ac8_redis_connection_error_isolated_in_reindex_and_delete(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """수용 기준 8 검증:

    Given IngestDocumentUseCase.execute 또는 delete_document에서 llm_cache.invalidate_all() 호출 시
          Redis 연결 오류가 발생할 때(경계 케이스)
    When 예외가 발생하면
    Then 경고 로그를 남기고 예외를 전파하지 않아
         문서 인제스트 결과 반환 및 문서 삭제 HTTP 204 응답이 정상 완료된다.
    """
    # 1. 재색인 완료 후 Redis 오류 격리
    deps = _make_ingest_deps()
    existing_doc = Document(
        id="doc-ac8-reindex",
        file_name="policy.txt",
        mime_type="text/plain",
        chunk_count=1,
        status="processed",
        created_at=datetime.now(UTC),
    )
    deps["doc_repo"].find_by_id = AsyncMock(return_value=existing_doc)
    broken_cache = AsyncMock()
    broken_cache.invalidate_all.side_effect = ConnectionError("Redis unavailable")

    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=deps["llm_provider"],
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=False,
        llm_cache=broken_cache,
    )

    with caplog.at_level("WARNING"):
        result = await use_case.execute(
            IngestDocumentCommand(
                document_id="doc-ac8-reindex",
                file_name="policy.txt",
                mime_type="text/plain",
                content=b"Reindexed document content",
            )
        )

    assert result.status == "processed"
    assert any(
        record.levelname == "WARNING" and "doc-ac8-reindex" in record.getMessage()
        for record in caplog.records
    )

    # 2. delete_document에서 app.state.llm_cache 경유 Redis 오류 격리
    caplog.clear()
    repo_mock = MagicMock(spec=DocumentRepository)
    repo_mock.remove = AsyncMock()
    vector_store_mock = MagicMock(spec=QdrantVectorAdapter)
    vector_store_mock.delete_by_document_id = AsyncMock()

    previous_llm_cache = getattr(app.state, "llm_cache", None)
    had_llm_cache = hasattr(app.state, "llm_cache")
    app.state.llm_cache = broken_cache
    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_vector_store] = lambda: vector_store_mock

    try:
        transport = ASGITransport(app=app)
        with caplog.at_level("WARNING"):
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.delete("/knowledge/documents/doc-ac8-delete")
    finally:
        app.dependency_overrides.clear()
        if had_llm_cache:
            app.state.llm_cache = previous_llm_cache
        elif hasattr(app.state, "llm_cache"):
            delattr(app.state, "llm_cache")

    assert response.status_code == 204
    assert any(
        record.levelname == "WARNING" and "doc-ac8-delete" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_main_lifespan_wires_llm_cache_to_app_state_and_knowledge_composition() -> None:
    """배선 검증: main.py lifespan이 llm_cache를 app.state와 knowledge composition에 연결한다."""
    test_app = FastAPI()
    sentinel_llm_cache = MagicMock()
    rag_comp = MagicMock(llm_cache=sentinel_llm_cache)
    knowledge_comp = MagicMock(vector_store=MagicMock(), ingest_use_case=MagicMock())

    mock_mongo_client = MagicMock()
    mock_mongo_db = MagicMock()
    mock_mongo_client.__getitem__.return_value = mock_mongo_db

    mock_redis = AsyncMock()
    mock_redis_cb = AsyncMock()
    mock_ask_consumer = AsyncMock()
    mock_ingest_consumer = AsyncMock()

    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "ai_service.main.get_settings",
                return_value=Settings(node_env="test"),
            )
        )
        stack.enter_context(
            patch("ai_service.main.AsyncIOMotorClient", return_value=mock_mongo_client)
        )
        stack.enter_context(
            patch("ai_service.main.Redis", side_effect=[mock_redis, mock_redis_cb])
        )
        stack.enter_context(
            patch("ai_service.main.build_rag_composition", new=AsyncMock(return_value=rag_comp))
        )
        mock_build_knowledge = stack.enter_context(
            patch(
                "ai_service.main.build_knowledge_composition",
                new=AsyncMock(return_value=knowledge_comp),
            )
        )
        stack.enter_context(
            patch("ai_service.main.AskRequestedConsumer", return_value=mock_ask_consumer)
        )
        stack.enter_context(
            patch("ai_service.main.IngestRequestedConsumer", return_value=mock_ingest_consumer)
        )

        async with lifespan(test_app):
            assert test_app.state.llm_cache is sentinel_llm_cache
            mock_build_knowledge.assert_awaited_once()
            _, kwargs = mock_build_knowledge.await_args
            assert kwargs.get("llm_cache") is sentinel_llm_cache
