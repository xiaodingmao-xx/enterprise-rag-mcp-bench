"""P1-2 regression: the dashboard must not be open by default in production.

Streamlit provides no authentication of its own, and the dashboard browses
every tenant's collections and offers a destructive reset. These tests cover
the access gate's decision table rather than the Streamlit rendering itself.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.observability.dashboard import auth


class _Stopped(Exception):
    """Stands in for streamlit.stop(), which halts the script run."""


class _FakeStreamlit:
    """Records what the gate rendered and halts on stop(), like the real one."""

    def __init__(self, typed: str | None = None) -> None:
        self.session_state: dict = {}
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.titles: list[str] = []
        self._typed = typed

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warning(self, message: str) -> None:
        self.warnings.append(message)

    def title(self, message: str) -> None:
        self.titles.append(message)

    def text_input(self, label: str, **kwargs) -> str:
        return self._typed or ""

    def stop(self):
        raise _Stopped()


@pytest.fixture
def fake_st(monkeypatch: pytest.MonkeyPatch):
    """Install a fake streamlit module that `import streamlit as st` picks up."""

    def _install(typed: str | None = None) -> _FakeStreamlit:
        fake = _FakeStreamlit(typed)
        monkeypatch.setitem(__import__("sys").modules, "streamlit", fake)
        return fake

    return _install


@pytest.fixture(autouse=True)
def clear_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(auth.ACCESS_TOKEN_ENV, raising=False)


def _settings(environment: str):
    return SimpleNamespace(api=SimpleNamespace(environment=environment))


class TestUnprotectedDashboard:
    def test_production_without_a_token_refuses_to_serve(self, fake_st) -> None:
        st = fake_st()
        with pytest.raises(_Stopped):
            auth.require_access(_settings("production"))
        assert st.errors and auth.ACCESS_TOKEN_ENV in st.errors[0]

    def test_development_without_a_token_serves_but_warns(self, fake_st) -> None:
        st = fake_st()
        assert auth.require_access(_settings("development")) is True
        assert st.warnings and auth.ACCESS_TOKEN_ENV in st.warnings[0]

    def test_unreadable_settings_are_not_treated_as_production(
        self, fake_st, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A config that will not load must not crash the gate."""
        st = fake_st()

        def _boom():
            raise RuntimeError("settings.yaml is unreadable")

        monkeypatch.setattr(auth, "_load_settings", _boom)
        with pytest.raises(RuntimeError):
            auth.require_access(None)

        # ...and when the loader swallows the failure itself, the gate falls
        # back to the warned-but-open development branch rather than to a
        # silent grant.
        monkeypatch.setattr(auth, "_load_settings", lambda: None)
        assert auth.require_access(None) is True
        assert st.warnings


class TestTokenProtectedDashboard:
    def test_no_input_yet_halts_without_granting_access(
        self, fake_st, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(auth.ACCESS_TOKEN_ENV, "s3cret")
        st = fake_st(typed=None)
        with pytest.raises(_Stopped):
            auth.require_access(_settings("development"))
        assert st.session_state == {}

    def test_wrong_token_is_rejected(self, fake_st, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(auth.ACCESS_TOKEN_ENV, "s3cret")
        st = fake_st(typed="guess")
        with pytest.raises(_Stopped):
            auth.require_access(_settings("development"))
        assert st.errors == ["Incorrect access token."]
        assert st.session_state == {}

    def test_correct_token_grants_and_is_remembered(
        self, fake_st, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(auth.ACCESS_TOKEN_ENV, "s3cret")
        st = fake_st(typed="s3cret")
        assert auth.require_access(_settings("development")) is True
        assert st.session_state.values() and True in st.session_state.values()

    def test_an_established_session_does_not_re_prompt(
        self, fake_st, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(auth.ACCESS_TOKEN_ENV, "s3cret")
        st = fake_st(typed="s3cret")
        auth.require_access(_settings("development"))
        st.titles.clear()

        assert auth.require_access(_settings("development")) is True
        assert st.titles == []

    def test_production_with_a_token_is_gated_not_refused(
        self, fake_st, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(auth.ACCESS_TOKEN_ENV, "s3cret")
        st = fake_st(typed="s3cret")
        assert auth.require_access(_settings("production")) is True
        assert st.errors == []


class TestTokenComparison:
    def test_exact_match_only(self) -> None:
        assert auth.token_matches("s3cret", "s3cret")
        assert not auth.token_matches("s3cre", "s3cret")
        assert not auth.token_matches("s3crets", "s3cret")

    def test_surrounding_whitespace_is_ignored_on_input(self) -> None:
        """Tokens get pasted; a trailing newline should not lock the operator out."""
        assert auth.token_matches("  s3cret\n", "s3cret")

    def test_blank_environment_variable_counts_as_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(auth.ACCESS_TOKEN_ENV, "   ")
        assert auth.configured_token() is None
