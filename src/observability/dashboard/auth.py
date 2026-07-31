"""Access gate for the Streamlit dashboard.

The dashboard reads across every tenant's collections and exposes a
destructive ``reset_all``, but Streamlit itself ships no authentication:
whoever reaches the port gets all of it. This module supplies the missing
front door.

Policy, mirroring the API's refusal to run production with local-dev auth
(:func:`src.api.app.create_app`):

* ``DASHBOARD_ACCESS_TOKEN`` set -- the token is required before any page
  renders.
* unset, environment is production -- refuse to serve at all, rather than
  silently exposing every tenant's data.
* unset, anywhere else -- serve, but say plainly that the dashboard is open.

This is a shared-secret door, not per-user identity: everyone who holds the
token sees the same cross-tenant view. Tightening the data layer to a
per-request ACL is tracked separately as the second half of P1-2.
"""

from __future__ import annotations

import hmac
import os
from typing import Any, Optional

ACCESS_TOKEN_ENV = "DASHBOARD_ACCESS_TOKEN"
_SESSION_KEY = "_dashboard_authenticated"
_PRODUCTION_ENVIRONMENTS = {"production", "prod"}


def configured_token() -> Optional[str]:
    """The shared secret, or None when the operator has not set one."""
    token = os.environ.get(ACCESS_TOKEN_ENV, "").strip()
    return token or None


def token_matches(supplied: str, expected: str) -> bool:
    """Constant-time comparison, so a wrong token leaks no prefix length."""
    return hmac.compare_digest(str(supplied).strip(), str(expected))


def is_production(settings: Any) -> bool:
    from src.api.config import environment

    return environment(settings) in _PRODUCTION_ENVIRONMENTS


def _load_settings() -> Any:
    try:
        from src.core.settings import load_settings

        return load_settings()
    except Exception:
        # A dashboard that cannot read its config must not fail open into a
        # permissive branch; treat the environment as unknown, which the
        # caller resolves as non-production.
        return None


def require_access(settings: Any = None) -> bool:
    """Gate the dashboard. Returns True when rendering may proceed.

    Renders its own login form and halts the script when access is denied,
    so callers can treat a False return as "stop".
    """
    import streamlit as st

    if settings is None:
        settings = _load_settings()

    expected = configured_token()

    if expected is None:
        if is_production(settings):
            st.error(
                f"The dashboard is disabled: set {ACCESS_TOKEN_ENV} to serve it in production."
            )
            st.stop()
            return False
        st.warning(
            f"No {ACCESS_TOKEN_ENV} is set, so this dashboard is open to anyone who can "
            "reach the port, across all tenants. Set the variable before exposing it "
            "beyond localhost."
        )
        return True

    if st.session_state.get(_SESSION_KEY):
        return True

    st.title("Modular RAG Dashboard")
    supplied = st.text_input("Access token", type="password")
    if not supplied:
        st.stop()
        return False
    if not token_matches(supplied, expected):
        st.error("Incorrect access token.")
        st.stop()
        return False

    st.session_state[_SESSION_KEY] = True
    return True
