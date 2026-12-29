import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any

from aiokafka import AIOKafkaConsumer
from redis.asyncio import Redis

from ai_service.core.events import JobEventPublisher
from ai_service.observability.schemas import RagasEvalPayload
from ai_service.rag.application.ask_command import AskCommand
from ai_service.rag.application.command.agentic_ask_command import AgenticAskCommand
from ai_service.rag.rag_composition import RagComposition
from ai_service.rag.schemas import ConversationSession

logger = logging.getLogger(__name__)

ASK_REQUESTED_TOPIC = "ai.rag.ask.requested"
CONSUMER_GROUP_ID = "ai-service-rag"

_SOURCES_PREFIX = "__SOURCES:"
_CONFIDENCE_PREFIX = "__CONFIDENCE:"
_REWRITTEN_QUERY_PREFIX = "__REWRITTEN_QUERY:"
_DEFAULT_ASK_TOP_K = 15
_DEFAULT_AGENTIC_TOP_K = 5


@dataclass(frozen=True)
class AskRequestedMessage:
    job_id: str
    user_id: str
    question: str
    top_k: int | None = None
    use_hyde: bool | None = None
    session_id: str | None = None
    conversation_history: list[dict[str, str]] | None = None

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "AskRequestedMessage":
        return cls(
            job_id=payload["jobId"],
            user_id=payload["userId"],
            question=payload["question"],
            top_k=payload.get("topK"),
            use_hyde=payload.get("useHyde"),
            session_id=payload.get("sessionId"),
            conversation_history=payload.get("conversationHistory"),
        )


class AskRequestedConsumer:
    def __init__(self, brokers: str, redis_client: Redis, composition: RagComposition) -> None:
        self._brokers = brokers
        self._redis = redis_client
        self._publisher = JobEventPublisher(redis_client)
        self._composition = composition
        self._consumer: AIOKafkaConsumer | None = None
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        self._consumer = AIOKafkaConsumer(
            ASK_REQUESTED_TOPIC,
            bootstrap_servers=self._brokers,
            group_id=CONSUMER_GROUP_ID,
            enable_auto_commit=True,
        )
        await self._consumer.start()
        self._task = asyncio.create_task(self._consume_loop())
        logger.info("AskRequestedConsumer started: topic=%s", ASK_REQUESTED_TOPIC)

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
        if self._consumer is not None:
            await self._consumer.stop()
        logger.info("AskRequestedConsumer stopped")

    async def _consume_loop(self) -> None:
        assert self._consumer is not None
        async for record in self._consumer:
            await self._handle_record(record.value)

    async def _handle_record(self, raw_value: bytes) -> None:
        payload = json.loads(raw_value.decode("utf-8"))
        message = AskRequestedMessage.from_payload(payload)

        try:
            await self._process(message)
        except Exception as exc:
            logger.exception("ask job 처리 실패: jobId=%s", message.job_id)
            await self._publisher.publish_error(message.job_id, str(exc))

    async def _process(self, message: AskRequestedMessage) -> None:
        composition = self._composition

        if composition.guardrail_enabled:
            verdict = composition.rag_validator.inspect_input(message.question)
            if not verdict.is_allowed():
                logger.warning("프롬프트 인젝션 차단: %s", verdict.get_reason())
                await self._publisher.publish_error(
                    message.job_id, "요청이 보안 정책에 의해 차단되었습니다."
                )
                return

        session, is_new_session = await self._resolve_session(message)
        if session is not None and not is_new_session:
            await self._publisher.publish_session(message.job_id, session.get_session_id())
        existing_session_id = (
            session.get_session_id() if (session is not None and not is_new_session) else None
        )

        complexity = composition.query_complexity_router.route(message.question)
        use_hyde = (
            message.use_hyde
            if message.use_hyde is not None
            else self._should_use_hyde(message.question, composition.hyde_max_query_words)
        )

        last_confidence: float | None = None
        last_missing: list[str] | None = None
        last_iteration: int | None = None
        last_refined_queries: list[str] | None = None
        is_budget_exhausted: bool = False
        last_rewritten_query: str | None = None
        eval_contexts: list[str] | None = None
        collected: list[str] = []
        sources: list[dict[str, Any]] | None = None
        # 에이전틱 경로는 자체 on_progress로 searching/generating/critiquing/refining을
        # 이미 관리하므로 여기서는 단순 경로에서만 "generating" 전환을 한 번 알린다.
        generating_announced = complexity == "complex"

        def on_contexts(contexts: list[str]) -> None:
            nonlocal eval_contexts
            eval_contexts = list(contexts)

        was_cancelled = False

        async def check_cancelled() -> bool:
            nonlocal was_cancelled
            if was_cancelled:
                return True
            try:
                is_cancelled = await self._redis.get(f"job:{message.job_id}:cancelled")
            except Exception:
                logger.warning(
                    "ask job 취소 상태 조회 실패 (정상 진행): jobId=%s",
                    message.job_id,
                    exc_info=True,
                )
                return False
            if is_cancelled:
                was_cancelled = True
                return True
            return False

        async def on_rewritten_query(rewritten_query: str) -> None:
            nonlocal last_rewritten_query
            if await check_cancelled():
                return
            last_rewritten_query = rewritten_query
            if rewritten_query.strip() and not generating_announced:
                await self._publisher.publish_progress(
                    message.job_id,
                    {
                        "iteration": 0,
                        "phase": "searching",
                        "rewrittenQuery": rewritten_query,
                    },
                )

        async def on_sources(received_sources: list[dict[str, Any]]) -> None:
            nonlocal sources, generating_announced
            if await check_cancelled():
                return
            sources = list(received_sources)
            await self._publisher.publish_sources(message.job_id, sources)
            if not generating_announced:
                await self._publisher.publish_progress(
                    message.job_id, {"iteration": 0, "phase": "generating"}
                )
                generating_announced = True

        async def on_confidence(meta: dict[str, Any]) -> None:
            nonlocal last_confidence, last_missing, is_budget_exhausted
            if await check_cancelled():
                return
            if "confidence" in meta:
                last_confidence = meta["confidence"]
            if "missing" in meta:
                last_missing = meta["missing"]
            if "isBudgetExhausted" in meta:
                is_budget_exhausted = bool(meta["isBudgetExhausted"])

        target_use_case: Any
        if complexity == "complex":
            target_use_case = composition.agentic_ask_use_case
            last_refined_queries = []

            async def on_progress(data: dict[str, Any]) -> None:
                nonlocal last_confidence, last_missing, last_iteration
                nonlocal last_refined_queries, is_budget_exhausted
                nonlocal last_rewritten_query
                if "confidence" in data:
                    last_confidence = data["confidence"]
                if "missing" in data:
                    last_missing = data["missing"]
                if "iteration" in data:
                    last_iteration = data["iteration"]
                if "isBudgetExhausted" in data:
                    is_budget_exhausted = bool(data["isBudgetExhausted"])
                if "rewrittenQuery" in data and data["rewrittenQuery"]:
                    last_rewritten_query = data["rewrittenQuery"]
                elif (
                    data.get("iteration") == 1
                    and data.get("phase") == "searching"
                    and data.get("nextQuery")
                ):
                    last_rewritten_query = data["nextQuery"]
                if "refinedQueries" in data and isinstance(data["refinedQueries"], list):
                    last_refined_queries = list(data["refinedQueries"])
                elif "nextQuery" in data and data["nextQuery"]:
                    if not (data.get("iteration") == 1 and data.get("phase") == "searching"):
                        nq = data["nextQuery"]
                        if last_refined_queries is None:
                            last_refined_queries = []
                        if nq not in last_refined_queries:
                            last_refined_queries.append(nq)
                await self._publisher.publish_progress(message.job_id, data)

            stream = composition.agentic_ask_use_case.execute(
                AgenticAskCommand(
                    question=message.question,
                    budget=composition.budget,
                    top_k=message.top_k or _DEFAULT_AGENTIC_TOP_K,
                    confidence_threshold=composition.confidence_threshold,
                    user_id=message.user_id,
                    conversation_history=message.conversation_history,
                    use_hyde=use_hyde,
                    on_progress=on_progress,
                    session_id=existing_session_id,
                    on_contexts=on_contexts,
                    is_cancelled=check_cancelled,
                    on_sources=on_sources,
                    on_confidence=on_confidence,
                )
            )
        else:
            target_use_case = composition.ask_use_case

            async def on_simple_progress(data: dict[str, Any]) -> None:
                await self._publisher.publish_progress(message.job_id, data)

            # 에이전틱 경로와 달리 단순 질문 경로는 검색 시작 신호가 없어
            # 프론트가 "검색 중" 표시를 못 하던 문제를 여기서 보강한다.
            await self._publisher.publish_progress(
                message.job_id, {"iteration": 0, "phase": "searching"}
            )
            stream = composition.ask_use_case.execute(
                AskCommand(
                    question=message.question,
                    top_k=message.top_k or _DEFAULT_ASK_TOP_K,
                    use_hyde=use_hyde,
                    user_id=message.user_id,
                    conversation_history=message.conversation_history,
                    session_id=existing_session_id,
                    on_progress=on_simple_progress,
                    on_contexts=on_contexts,
                    is_cancelled=check_cancelled,
                    on_sources=on_sources,
                    on_confidence=on_confidence,
                    on_rewritten_query=on_rewritten_query,
                )
            )

        use_structured_callbacks = (
            getattr(target_use_case, "supports_structured_metadata_callbacks", False) is True
        )

        async def _emit_token(token_chunk: str) -> None:
            nonlocal generating_announced
            if not generating_announced:
                await self._publisher.publish_progress(
                    message.job_id, {"iteration": 0, "phase": "generating"}
                )
                generating_announced = True
            safe = composition.secret_pii_scanner.mask(token_chunk)
            collected.append(safe)
            await self._publisher.publish_token(message.job_id, safe)

        try:
            async for chunk in stream:
                if await check_cancelled():
                    logger.info("ask job 취소 감지됨: jobId=%s", message.job_id)
                    break

                if use_structured_callbacks:
                    await _emit_token(chunk)
                    continue

                if chunk.startswith(_REWRITTEN_QUERY_PREFIX):
                    last_rewritten_query = chunk[len(_REWRITTEN_QUERY_PREFIX) :]
                    if last_rewritten_query.strip() and not generating_announced:
                        await self._publisher.publish_progress(
                            message.job_id,
                            {
                                "iteration": 0,
                                "phase": "searching",
                                "rewrittenQuery": last_rewritten_query,
                            },
                        )
                elif chunk.startswith(_SOURCES_PREFIX):
                    raw_sources = chunk[len(_SOURCES_PREFIX) :]
                    try:
                        parsed_sources = json.loads(raw_sources)
                    except json.JSONDecodeError:
                        logger.warning(
                            "레거시 __SOURCES JSON 파싱 실패 (일반 토큰으로 폴백): jobId=%s",
                            message.job_id,
                        )
                        await _emit_token(chunk)
                        continue
                    if not isinstance(parsed_sources, list):
                        logger.warning(
                            "레거시 __SOURCES 페이로드 타입 불일치 (일반 토큰으로 폴백): "
                            "jobId=%s, type=%s",
                            message.job_id,
                            type(parsed_sources).__name__,
                        )
                        await _emit_token(chunk)
                        continue
                    sources = parsed_sources
                    await self._publisher.publish_sources(message.job_id, sources)
                    if not generating_announced:
                        await self._publisher.publish_progress(
                            message.job_id, {"iteration": 0, "phase": "generating"}
                        )
                        generating_announced = True
                elif chunk.startswith(_CONFIDENCE_PREFIX):
                    raw_meta = chunk[len(_CONFIDENCE_PREFIX) :]
                    try:
                        parsed_meta = json.loads(raw_meta)
                    except json.JSONDecodeError:
                        logger.warning(
                            "레거시 __CONFIDENCE JSON 파싱 실패 (일반 토큰으로 폴백): jobId=%s",
                            message.job_id,
                        )
                        await _emit_token(chunk)
                        continue
                    if not isinstance(parsed_meta, dict):
                        logger.warning(
                            "레거시 __CONFIDENCE 페이로드 타입 불일치 (일반 토큰으로 폴백): "
                            "jobId=%s, type=%s",
                            message.job_id,
                            type(parsed_meta).__name__,
                        )
                        await _emit_token(chunk)
                        continue
                    if "confidence" in parsed_meta:
                        last_confidence = parsed_meta["confidence"]
                    if "missing" in parsed_meta:
                        last_missing = parsed_meta["missing"]
                    if "isBudgetExhausted" in parsed_meta:
                        is_budget_exhausted = bool(parsed_meta["isBudgetExhausted"])
                else:
                    await _emit_token(chunk)
        finally:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                await aclose()

        if session is not None and (collected or was_cancelled):
            full_response = "".join(collected) if collected else "답변 생성이 중단되었습니다."
            updated = session.append_turn(
                message.question,
                full_response,
                sources=sources,
                confidence=last_confidence,
                missing=last_missing,
                iterations=last_iteration,
                is_cancelled=was_cancelled,
                refined_queries=last_refined_queries,
                is_budget_exhausted=is_budget_exhausted,
                rewritten_query=last_rewritten_query,
            )
            if is_new_session:
                persisted = await composition.session_repo.persist(updated)
                if persisted is not None:
                    await self._publisher.publish_session(
                        message.job_id, persisted.get_session_id()
                    )
            else:
                await composition.session_repo.update(updated)

        done_data: dict[str, Any] | None = None
        if last_confidence is not None and last_missing is not None:
            done_data = {
                "confidence": last_confidence,
                "missing": last_missing,
            }
            if complexity == "complex" or is_budget_exhausted:
                done_data["isBudgetExhausted"] = is_budget_exhausted
            if last_iteration is not None:
                done_data["iterations"] = last_iteration
            if last_refined_queries is not None:
                done_data["refinedQueries"] = last_refined_queries
        elif is_budget_exhausted:
            done_data = {
                "confidence": 0.0,
                "missing": [],
                "isBudgetExhausted": True,
            }

        if last_rewritten_query is not None:
            if done_data is None:
                done_data = {}
            done_data["rewrittenQuery"] = last_rewritten_query

        if was_cancelled:
            if done_data is None:
                done_data = {}
            done_data["isCancelled"] = True

        await self._publisher.publish_done(message.job_id, done_data)

        if not was_cancelled and collected and composition.ragas_eval_service is not None:
            try:
                context_texts = (
                    eval_contexts
                    if eval_contexts is not None
                    else [
                        s["snippet"]
                        for s in (sources or [])
                        if isinstance(s, dict) and s.get("snippet")
                    ]
                )
                full_response = "".join(collected)
                await composition.ragas_eval_service.evaluate(
                    RagasEvalPayload(
                        trace_id=message.job_id,
                        question=message.question,
                        answer=full_response,
                        contexts=context_texts,
                    )
                )
            except Exception as e:
                logger.warning(
                    "RAGAS 평가 실행 실패 (jobId=%s): %s",
                    message.job_id,
                    e,
                    exc_info=True,
                )

    async def _resolve_session(
        self, message: AskRequestedMessage
    ) -> tuple[ConversationSession | None, bool]:
        session_repo = self._composition.session_repo

        if message.session_id:
            return await session_repo.find_by_id(message.session_id), False
        if message.user_id:
            return ConversationSession.create(message.user_id, message.question), True
        return None, False

    @staticmethod
    def _should_use_hyde(question: str, max_words: int) -> bool:
        return len([w for w in question.strip().split() if w]) <= max_words
