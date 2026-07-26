"""Console encoding helpers shared by the CLI scripts."""

from __future__ import annotations

import sys

__all__ = ["configure_utf8_console"]


def configure_utf8_console() -> None:
    """Make stdout/stderr UTF-8 on Windows, in place.

    The obvious implementation -- ``sys.stdout = io.TextIOWrapper(sys.stdout.buffer,
    encoding="utf-8")`` -- is unsafe in an importable module. It orphans the
    previous wrapper, and a TextIOWrapper closes its underlying buffer when it is
    garbage collected. Under pytest that buffer is the capture temp file, so the
    collection phase dies with ``ValueError: I/O operation on closed file`` as soon
    as a GC pass happens to run -- which made it look like an unrelated,
    load-dependent failure.

    ``reconfigure()`` mutates the existing stream instead, so nothing is orphaned
    and nothing gets closed.
    """
    if sys.platform != "win32":
        return

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            # Not a TextIOWrapper (redirected to a plain object, or already
            # replaced by a test harness); leave it alone.
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            # Detached or closed stream: encoding is not worth failing over.
            pass
