"""Backstage record. Written only when CHOTTA_TRACE_DIR is set, never shown to the audience."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("chotta_bheem")


def write_trace(trace: dict[str, Any], directory: str | None) -> Path | None:
    """Write one run's trace as JSON and return its path, or None if tracing is off or fails."""
    if not directory or not trace:
        return None
    try:
        folder = Path(directory).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha1(str(trace.get("premise", "")).encode("utf-8")).hexdigest()[:8]
        path = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{digest}.json"
        path.write_text(json.dumps(trace, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return path
    except OSError as exc:  # a trace is a convenience; losing one must not cost the answer
        log.warning("could not write trace: %r", exc)
        return None
