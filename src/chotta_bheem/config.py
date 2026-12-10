"""Settings, all from the environment, so the tool's surface stays one premise wide."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

ROLES = ("framer", "columns", "judges", "writer")
EFFORTS = ("low", "medium", "high", "xhigh", "max")

# api: the server calls Claude itself, with its own key, nine positions in parallel.
# host: no key and no model calls; the model the person is already talking to
#       does the generating, step by step through the tools.
ENGINES = ("auto", "api", "host")

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = {"framer": "medium", "columns": "low", "judges": "medium", "writer": "medium"}

# Models that accept speed="fast" on the Claude API.
FAST_MODELS = frozenset({"claude-opus-5-5", "claude-fable-5-2"})

# Output length bands, nodes allowed into the answer, and per-node cost by depth.
DEPTHS = {
    "quick": {"words": (110, 170), "k": (2, 3), "node_cost": 1.2},
    "standard": {"words": (180, 300), "k": (3, 4), "node_cost": 0.9},
    "deep": {"words": (340, 520), "k": (4, 6), "node_cost": 0.5},
}


# Claude's connectors give a tool call 240 seconds. Finish, or fail cleanly, inside that.
DEFAULT_DEADLINE = 225.0


def _engine(env: Mapping[str, str]) -> str:
    raw = env.get("CHOTTA_ENGINE", "").strip().lower() or "auto"
    if raw not in ENGINES:
        raise ValueError("CHOTTA_ENGINE must be auto, api or host")
    if raw == "auto":
        keyed = any(env.get(k, "").strip() for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"))
        return "api" if keyed else "host"
    return raw


def _deadline(raw: str) -> float | None:
    raw = raw.strip().lower()
    if not raw:
        return DEFAULT_DEADLINE
    if raw in {"0", "off", "none"}:
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("CHOTTA_DEADLINE must be a number of seconds, or off") from None
    return value if value > 0 else None


@dataclass(frozen=True)
class Settings:
    models: Mapping[str, str]
    efforts: Mapping[str, str]
    fast: bool = False
    timeout: float = 180.0
    concurrency: int = 9
    trace_dir: str | None = None
    deadline: float | None = DEFAULT_DEADLINE
    engine: str = "api"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        base = env.get("CHOTTA_MODEL", "").strip() or DEFAULT_MODEL
        models = {r: env.get(f"CHOTTA_MODEL_{r.upper()}", "").strip() or base for r in ROLES}
        efforts = {}
        for r in ROLES:
            value = env.get(f"CHOTTA_EFFORT_{r.upper()}", "").strip().lower() or DEFAULT_EFFORT[r]
            if value not in EFFORTS:
                raise ValueError(f"CHOTTA_EFFORT_{r.upper()} must be one of {', '.join(EFFORTS)}")
            efforts[r] = value
        return cls(
            models=models,
            efforts=efforts,
            fast=env.get("CHOTTA_FAST", "").strip().lower() in {"1", "true", "yes", "on"},
            timeout=float(env.get("CHOTTA_TIMEOUT", "") or 180.0),
            concurrency=max(1, int(env.get("CHOTTA_CONCURRENCY", "") or 9)),
            trace_dir=env.get("CHOTTA_TRACE_DIR", "").strip() or None,
            deadline=_deadline(env.get("CHOTTA_DEADLINE", "")),
            engine=_engine(env),
        )
