import asyncio
import threading
import time
from typing import Any

import pytest

from ai_service.core.config import Settings
from ai_service.llm_gateway.application.langsmith_tracing_service import (
    LangSmithTracingService,
    LlmRunParams,
)


class RecordingLangSmithClient:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.updated: list[dict[str, Any]] = []

    def create_run(self, **kwargs: Any) -> None:
        self.created.append(kwargs)

    def update_run(self, run_id: str, **kwargs: Any) -> None:
        self.updated.append({"run_id": run_id, **kwargs})


def _params() -> LlmRunParams:
    return LlmRunParams(
        name="llm-gateway",
        messages=[{"role": "user", "content": "hi"}],
        answer="hello",
        model="model-a",
        completion_tokens=1,
        feature="qa",
        tenant="default",
        start_time=0.0,
        end_time=1.0,
    )


async def test_disabled_by_default_does_nothing() -> None:
    settings = Settings(langsmith_tracing=False, langsmith_api_key="key")
    client = RecordingLangSmithClient()
    service = LangSmithTracingService(settings, client_factory=lambda _: client)

    await service.log_llm_run(_params())

    assert client.created == []


async def test_enabled_records_run() -> None:
    settings = Settings(langsmith_tracing=True, langsmith_api_key="key")
    client = RecordingLangSmithClient()
    service = LangSmithTracingService(settings, client_factory=lambda _: client)

    await service.log_llm_run(_params())

    assert len(client.created) == 1
    assert client.created[0]["name"] == "llm-gateway"
    assert len(client.updated) == 1
    assert client.updated[0]["outputs"]["answer"] == "hello"


async def test_client_failure_is_swallowed() -> None:
    settings = Settings(langsmith_tracing=True, langsmith_api_key="key")

    def factory(_: str) -> RecordingLangSmithClient:
        raise ConnectionError("network down")

    service = LangSmithTracingService(settings, client_factory=factory)

    await service.log_llm_run(_params())


async def test_disabled_when_api_key_missing_does_nothing() -> None:
    settings = Settings(langsmith_tracing=True, langsmith_api_key=None)
    called = False

    def factory(_: str) -> RecordingLangSmithClient:
        nonlocal called
        called = True
        return RecordingLangSmithClient()

    service = LangSmithTracingService(settings, client_factory=factory)

    await service.log_llm_run(_params())

    assert called is False


async def test_enabled_records_feature_tenant_and_model_in_tags_and_metadata() -> None:
    settings = Settings(
        langsmith_tracing=True, langsmith_api_key="key", langsmith_project="proj-x"
    )
    client = RecordingLangSmithClient()
    service = LangSmithTracingService(settings, client_factory=lambda _: client)
    params = LlmRunParams(
        name="llm-gateway",
        messages=[{"role": "user", "content": "hi"}],
        answer="hello",
        model="gpt-4o-mini",
        completion_tokens=2,
        feature="contextual-prefix",
        tenant="tenant-42",
        start_time=10.0,
        end_time=11.0,
    )

    await service.log_llm_run(params)

    assert len(client.created) == 1
    created = client.created[0]
    assert created["name"] == "llm-gateway"
    assert created["run_type"] == "llm"
    assert created["inputs"] == {"messages": params.messages}
    assert created["start_time"] == 10.0
    assert created["project_name"] == "proj-x"
    assert created["tags"] == ["feature:contextual-prefix", "tenant:tenant-42"]
    assert created["extra"] == {
        "metadata": {
            "feature": "contextual-prefix",
            "tenant": "tenant-42",
            "model": "gpt-4o-mini",
        }
    }
    assert len(client.updated) == 1
    assert client.updated[0]["run_id"] == created["id"]


async def test_log_llm_run_offloads_blocking_io_to_worker_thread() -> None:
    settings = Settings(langsmith_tracing=True, langsmith_api_key="key")
    main_thread = threading.current_thread()
    observed_threads: list[threading.Thread] = []
    timeline: list[str] = []

    class SlowLangSmithClient(RecordingLangSmithClient):
        def create_run(self, **kwargs: Any) -> None:
            observed_threads.append(threading.current_thread())
            time.sleep(0.08)
            super().create_run(**kwargs)
            timeline.append("create_run_done")

    client = SlowLangSmithClient()

    def factory(_: str) -> SlowLangSmithClient:
        observed_threads.append(threading.current_thread())
        return client

    service = LangSmithTracingService(settings, client_factory=factory)

    async def concurrent_task() -> None:
        await asyncio.sleep(0.01)
        timeline.append("concurrent_done")

    await asyncio.gather(service.log_llm_run(_params()), concurrent_task())

    assert len(observed_threads) == 2
    assert all(t is not main_thread for t in observed_threads)
    assert timeline == ["concurrent_done", "create_run_done"]


async def test_log_llm_run_propagates_cancelled_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(langsmith_tracing=True, langsmith_api_key="key")
    client = RecordingLangSmithClient()
    service = LangSmithTracingService(settings, client_factory=lambda _: client)

    async def cancelled_to_thread(*args: Any, **kwargs: Any) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr(asyncio, "to_thread", cancelled_to_thread)

    with pytest.raises(asyncio.CancelledError):
        await service.log_llm_run(_params())
