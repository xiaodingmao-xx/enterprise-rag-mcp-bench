"""Guards against import-time side effects that silently break test collection.

Two defects of this class were found together, and both were invisible in normal
runs because their only symptom was that pytest quietly stopped collecting:

1. The CLI scripts rebound ``sys.stdout``/``sys.stderr`` to fresh TextIOWrapper
   objects at import time. The orphaned wrapper closes its underlying buffer when
   garbage collected -- under pytest that buffer is the capture temp file, so
   collection died at whatever module the GC pass happened to land on. 516 tests
   were never collected.
2. A test module installed stub ``mcp`` modules into ``sys.modules`` guarded on
   "is mcp imported yet" rather than "is mcp installed", permanently shadowing
   the real SDK for every later importer.

Both are cheap to assert against and expensive to rediscover.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys

import pytest

CLI_SCRIPT_MODULES = [
    "scripts.build_enterprise_mini_subset",
    "scripts.evaluate",
    "scripts.ingest",
    "scripts.query",
    "scripts.run_ablation_eval",
]


class TestConsoleConfiguration:
    def test_does_not_replace_stdout_object(self) -> None:
        from scripts._console import configure_utf8_console

        before_out, before_err = sys.stdout, sys.stderr
        configure_utf8_console()

        assert sys.stdout is before_out
        assert sys.stderr is before_err

    def test_is_idempotent(self) -> None:
        from scripts._console import configure_utf8_console

        configure_utf8_console()
        stream = sys.stdout
        configure_utf8_console()

        assert sys.stdout is stream

    def test_tolerates_stream_without_reconfigure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from scripts._console import configure_utf8_console

        class Bare:
            """Stand-in for a redirected stream that is not a TextIOWrapper."""

        monkeypatch.setattr(sys, "stdout", Bare())
        monkeypatch.setattr(sys, "stderr", Bare())

        configure_utf8_console()  # must not raise

    @pytest.mark.parametrize("module_name", CLI_SCRIPT_MODULES)
    def test_importing_cli_script_leaves_stdout_intact(self, module_name: str) -> None:
        """Importing a CLI entry point must not swap the process streams."""
        before_out, before_err = sys.stdout, sys.stderr

        importlib.import_module(module_name)

        assert sys.stdout is before_out, f"{module_name} replaced sys.stdout at import time"
        assert sys.stderr is before_err, f"{module_name} replaced sys.stderr at import time"


class TestMCPModuleHygiene:
    def test_real_sdk_is_not_shadowed_by_test_stubs(self) -> None:
        """If the real mcp SDK is installed, no test may leave a stub in its place."""
        if importlib.util.find_spec("mcp") is None:
            pytest.skip("mcp SDK not installed; stubbing is expected")

        # Importing the stubbing module first is the exact ordering that broke.
        importlib.import_module("tests.unit.test_acl_mcp_access")

        from mcp.server.lowlevel import Server  # must resolve to the real SDK

        assert Server is not None
