from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi import Request

from ai_service.knowledge.application.ingest_document_use_case import IngestDocumentUseCase
from ai_service.knowledge.dependencies import (
    get_ingest_use_case,
    get_llm_cache,
    get_semantic_cache,
)


def test_get_ingest_use_case_returns_use_case_from_app_state() -> None:
    mock_request = MagicMock(spec=Request)
    mock_use_case = MagicMock(spec=IngestDocumentUseCase)
    mock_request.app.state.ingest_use_case = mock_use_case

    result = get_ingest_use_case(mock_request)

    assert result is mock_use_case


def test_get_llm_cache_returns_cache_from_app_state() -> None:
    mock_request = MagicMock(spec=Request)
    mock_cache = MagicMock()
    mock_request.app.state = SimpleNamespace(llm_cache=mock_cache)

    result = get_llm_cache(mock_request)

    assert result is mock_cache


def test_get_llm_cache_returns_none_when_absent_on_app_state() -> None:
    mock_request = MagicMock(spec=Request)
    mock_request.app.state = SimpleNamespace()

    result = get_llm_cache(mock_request)

    assert result is None


def test_get_semantic_cache_returns_cache_from_app_state() -> None:
    mock_request = MagicMock(spec=Request)
    mock_cache = MagicMock()
    mock_request.app.state = SimpleNamespace(semantic_cache=mock_cache)

    result = get_semantic_cache(mock_request)

    assert result is mock_cache


def test_get_semantic_cache_returns_none_when_absent_on_app_state() -> None:
    mock_request = MagicMock(spec=Request)
    mock_request.app.state = SimpleNamespace()

    result = get_semantic_cache(mock_request)

    assert result is None
