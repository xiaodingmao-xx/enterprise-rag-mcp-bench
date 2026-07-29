from __future__ import annotations

from types import SimpleNamespace

from src.core.query_engine.hybrid_search import HybridSearch
from src.core.query_engine.query_rewriter import LLMQueryRewriter, NoopQueryRewriter
from src.core.settings import RetrievalSettings
from src.libs.llm.base_llm import ChatResponse
from src.libs.llm.llm_factory import LLMFactory


class _FakeLLM:
    def chat(self, messages, trace=None, **kwargs):
        del trace, kwargs
        assert messages[-1].role == "user"
        assert "source query" in messages[-1].content
        return ChatResponse(content="rewritten query", model="fake")


def _settings_with_query_rewrite(**query_rewrite):
    return SimpleNamespace(
        retrieval=SimpleNamespace(query_rewrite=query_rewrite),
        llm=SimpleNamespace(provider="fake"),
    )


def test_sparse_default_is_sqlite_fts5():
    assert (
        RetrievalSettings.__dataclass_fields__["sparse_backend"].default
        == "sqlite_fts5"
    )


def test_llm_provider_builds_working_llm_rewriter(monkeypatch):
    fake_llm = _FakeLLM()
    create_calls = []

    def _create(settings):
        create_calls.append(settings)
        return fake_llm

    monkeypatch.setattr(LLMFactory, "create", _create)
    settings = _settings_with_query_rewrite(
        enabled=True,
        provider="llm",
        timeout_seconds=1.5,
        token_budget=64,
    )

    rewriter = HybridSearch._build_query_rewriter(settings)
    result = rewriter.rewrite("source query")

    assert isinstance(rewriter, LLMQueryRewriter)
    assert result.rewritten_query == "rewritten query"
    assert result.rewrite_strategy == "llm"
    assert create_calls == [settings]


def test_disabled_llm_provider_does_not_construct_llm(monkeypatch):
    def _unexpected_create(settings):
        raise AssertionError(f"LLMFactory.create called for disabled settings: {settings}")

    monkeypatch.setattr(LLMFactory, "create", _unexpected_create)
    settings = _settings_with_query_rewrite(enabled=False, provider="llm")

    rewriter = HybridSearch._build_query_rewriter(settings)

    assert isinstance(rewriter, NoopQueryRewriter)
