import asyncio
import inspect
import logging
import math
import time
from collections.abc import AsyncIterator
from typing import Any

from ai_service.llm_gateway.application.cost_tracking_service import (
    CostTrackingService,
    TrackParams,
)
from ai_service.llm_gateway.application.fallback_service import FallbackService
from ai_service.llm_gateway.application.langsmith_tracing_service import (
    LangSmithTracingService,
    LlmRunParams,
)
from ai_service.llm_gateway.application.llm_routing_service import LlmRoutingService
from ai_service.llm_gateway.schemas import GatewayCallCommand, TokenUsage

logger = logging.getLogger(__name__)

APPROX_CHARS_PER_TOKEN = 4


async def _safe_aclose(stream: Any) -> None:
    aclose = getattr(stream, "aclose", None)
    if not callable(aclose):
        return
    try:
        result = aclose()
        if inspect.isawaitable(result):
            await result
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.warning(
            "LlmGatewayService 하위 스트림 종료 실패 (무시하고 계속 진행)",
            exc_info=True,
        )


class LlmGatewayService:
    def __init__(
        self,
        fallback: FallbackService,
        cost_tracking: CostTrackingService,
        routing: LlmRoutingService,
        langsmith_tracing: LangSmithTracingService | None = None,
    ) -> None:
        self._fallback = fallback
        self._cost_tracking = cost_tracking
        self._routing = routing
        self._langsmith_tracing = langsmith_tracing
        self._background_tasks: set[asyncio.Task[None]] = set()

    async def stream(self, command: GatewayCallCommand) -> AsyncIterator[str]:
        chain = self._routing.resolve_chain(command.preferred_model)
        start_time = time.time()

        used_model = chain[0]
        prompt_tokens = sum(
            math.ceil(len(m.content) / APPROX_CHARS_PER_TOKEN) for m in command.messages
        )
        attempted_models: list[str] = []
        output_tokens: list[str] = []

        fallback_stream = self._fallback.stream_with_fallback(command.messages, chain)
        try:
            async for chunk in fallback_stream:
                used_model = chunk.model
                models = chunk.attempted if chunk.attempted else (chunk.model,)
                for model in models:
                    if model not in attempted_models:
                        attempted_models.append(model)
                if chunk.token is not None:
                    output_tokens.append(chunk.token)
                    yield chunk.token
        finally:
            await _safe_aclose(fallback_stream)

        output_text = "".join(output_tokens)
        completion_tokens = (
            math.ceil(len(output_text) / APPROX_CHARS_PER_TOKEN) if output_text else 0
        )

        await self._cost_tracking.track(
            TrackParams(
                model=used_model,
                feature=command.feature,
                tenant=command.tenant,
                usage=TokenUsage.of(prompt_tokens, completion_tokens),
                fallback_used=used_model != chain[0],
                attempted_models=attempted_models,
            )
        )

        if self._langsmith_tracing is not None:
            task = asyncio.create_task(
                self._langsmith_tracing.log_llm_run(
                    LlmRunParams(
                        name="llm-gateway",
                        messages=[{"role": m.role, "content": m.content} for m in command.messages],
                        answer=output_text,
                        model=used_model,
                        completion_tokens=completion_tokens,
                        feature=command.feature,
                        tenant=command.tenant,
                        start_time=start_time,
                        end_time=time.time(),
                    )
                )
            )
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

    async def wait_background_tasks(self) -> None:
        tasks = list(self._background_tasks)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
            for task in tasks:
                if task.done():
                    self._background_tasks.discard(task)
